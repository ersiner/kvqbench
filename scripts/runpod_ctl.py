#!/usr/bin/env python3
"""runpod_ctl.py — self-contained RunPod control CLI (stdlib only).

Drives the RunPod GraphQL API at https://api.runpod.io/graphql to provision /
inspect / SSH-into / terminate a single on-demand GPU pod for the kvarn_bench
suite. No third-party deps (urllib + json only).

Subcommands
-----------
    create            provision a 1x RTX 4090 on-demand (community cloud),
                      inject our SSH public key, poll until the public SSH
                      endpoint is exposed, and print POD_ID + an eval-able
                      `export RUNPOD_SSH_HOST=... RUNPOD_SSH_PORT=...` line.
    status <pod_id>   print the pod's desiredStatus + runtime port mappings.
    ssh <pod_id>      print the ready-to-run ssh command (and host/port exports).
    terminate <pod_id>  destroy the pod.

API key resolution (never hardcoded), first match wins:
    1. env RUNPOD_API_KEY
    2. file ~/.runpod_key  (first non-empty line)

The key is sent as a query parameter (?api_key=KEY), matching RunPod's GraphQL
endpoint convention.

Examples
--------
    python scripts/runpod_ctl.py create
    eval "$(python scripts/runpod_ctl.py ssh <POD_ID>)"   # sets HOST/PORT env
    python scripts/runpod_ctl.py status <POD_ID>
    python scripts/runpod_ctl.py terminate <POD_ID>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Defaults (override via flags on `create`)
# ---------------------------------------------------------------------------
API_URL = "https://api.runpod.io/graphql"
DEFAULT_GPU = "NVIDIA GeForce RTX 4090"
# A recent, broadly-available runpod/pytorch image tag. Override with --image.
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_NAME = "kvarn-bench"
DEFAULT_DISK_GB = 40
DEFAULT_VOLUME_GB = 0
DEFAULT_PORTS = "22/tcp"
DEFAULT_CLOUD = "COMMUNITY"
DEFAULT_VCPU = 4
DEFAULT_MEM_GB = 20

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PUBKEY_PATH = os.path.join(_REPO_ROOT, "remote", "id_ed25519.pub")
HOME_KEY_PATH = os.path.expanduser("~/.runpod_key")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class RunPodError(RuntimeError):
    """Raised for any RunPod API / configuration failure (clear message)."""


# ---------------------------------------------------------------------------
# API key + public key resolution
# ---------------------------------------------------------------------------
def resolve_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(HOME_KEY_PATH):
        try:
            with open(HOME_KEY_PATH) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        return line
        except OSError as exc:
            raise RunPodError(f"Could not read {HOME_KEY_PATH}: {exc}") from exc
    raise RunPodError(
        "No RunPod API key found. Set env RUNPOD_API_KEY or put the key in "
        f"{HOME_KEY_PATH}. (The key is never hardcoded.)"
    )


def read_pubkey(path: str) -> str:
    if not os.path.exists(path):
        raise RunPodError(
            f"SSH public key not found at {path}. Generate one with:\n"
            f"  ssh-keygen -t ed25519 -N '' -C kvarn-bench "
            f"-f {os.path.join(_REPO_ROOT, 'remote', 'id_ed25519')}"
        )
    with open(path) as fh:
        content = fh.read().strip()
    if not content:
        raise RunPodError(f"SSH public key at {path} is empty.")
    return content


# ---------------------------------------------------------------------------
# GraphQL transport
# ---------------------------------------------------------------------------
def gql(query: str, api_key: str, variables: Optional[Dict[str, Any]] = None,
        timeout: int = 60) -> Dict[str, Any]:
    """POST a GraphQL query; return ``data`` or raise RunPodError on any error."""
    url = f"{API_URL}?api_key={urllib.parse.quote(api_key)}"
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json",
                 "User-Agent": "curl/8.4.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            pass
        raise RunPodError(
            f"RunPod API HTTP {exc.code} {exc.reason}. "
            f"{'Check your API key. ' if exc.code in (401, 403) else ''}"
            f"{detail[:500]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RunPodError(f"Network error reaching RunPod API: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise RunPodError(f"RunPod API returned non-JSON response: {exc}") from exc

    if isinstance(payload, dict) and payload.get("errors"):
        msgs = "; ".join(e.get("message", str(e)) for e in payload["errors"])
        raise RunPodError(f"RunPod GraphQL error: {msgs}")
    data = payload.get("data") if isinstance(payload, dict) else None
    if data is None:
        raise RunPodError(f"RunPod API returned no data: {payload}")
    return data


# ---------------------------------------------------------------------------
# GraphQL value escaping (we inline values; escape strings safely)
# ---------------------------------------------------------------------------
def _gql_str(s: str) -> str:
    """Escape a Python string into a GraphQL string literal (with quotes)."""
    out = (
        s.replace("\\", "\\\\")
         .replace('"', '\\"')
         .replace("\n", "\\n")
         .replace("\r", "\\r")
         .replace("\t", "\\t")
    )
    return f'"{out}"'


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------
def cmd_create(args: argparse.Namespace) -> int:
    api_key = resolve_api_key()
    pubkey = read_pubkey(args.pubkey)

    # env passed to the container; PUBLIC_KEY is what runpod/* images install into
    # authorized_keys at boot so we can SSH in.
    env_entries = [{"key": "PUBLIC_KEY", "value": pubkey}]
    env_gql = ", ".join(
        "{key: %s, value: %s}" % (_gql_str(e["key"]), _gql_str(e["value"]))
        for e in env_entries
    )

    mutation = (
        "mutation {\n"
        "  podFindAndDeployOnDemand(input: {\n"
        f"    cloudType: {args.cloud},\n"
        "    gpuCount: 1,\n"
        f"    volumeInGb: {int(args.volume_gb)},\n"
        f"    containerDiskInGb: {int(args.disk_gb)},\n"
        f"    minVcpuCount: {int(args.min_vcpu)},\n"
        f"    minMemoryInGb: {int(args.min_mem_gb)},\n"
        f"    gpuTypeId: {_gql_str(args.gpu)},\n"
        f"    name: {_gql_str(args.name)},\n"
        f"    imageName: {_gql_str(args.image)},\n"
        f"    ports: {_gql_str(args.ports)},\n"
        "    supportPublicIp: true,\n"
        "    startSsh: true,\n"
        f"    env: [{env_gql}]\n"
        "  }) {\n"
        "    id\n"
        "    imageName\n"
        "    machineId\n"
        "    desiredStatus\n"
        "    machine { podHostId }\n"
        "  }\n"
        "}"
    )

    if args.dry_run:
        print(mutation)
        return 0

    print(f"[create] requesting 1x '{args.gpu}' ({args.cloud}) image={args.image} ...",
          file=sys.stderr)
    data = gql(mutation, api_key)
    pod = data.get("podFindAndDeployOnDemand")
    if not pod or not pod.get("id"):
        raise RunPodError(
            "podFindAndDeployOnDemand returned no pod. The requested GPU may be "
            "unavailable in the chosen cloud; retry, change --cloud, or pick "
            "another --gpu."
        )
    pod_id = pod["id"]
    print(f"[create] pod created: id={pod_id} status={pod.get('desiredStatus')}",
          file=sys.stderr)

    host, port = _poll_ssh_endpoint(pod_id, api_key, args.timeout, args.poll_interval)

    # ---- machine-parseable output on stdout -----------------------------
    print(f"POD_ID={pod_id}")
    if host and port:
        print(f"export RUNPOD_SSH_HOST={host}")
        print(f"export RUNPOD_SSH_PORT={port}")
        print(f"# ssh -i {os.path.join(_REPO_ROOT, 'remote', 'id_ed25519')} "
              f"-p {port} root@{host}")
    else:
        print("# SSH endpoint not exposed yet; re-run: "
              f"python scripts/runpod_ctl.py status {pod_id}")
    return 0


# ---------------------------------------------------------------------------
# pod query + SSH endpoint extraction
# ---------------------------------------------------------------------------
def _query_pod(pod_id: str, api_key: str) -> Dict[str, Any]:
    query = (
        "query {\n"
        f"  pod(input: {{podId: {_gql_str(pod_id)}}}) {{\n"
        "    id\n"
        "    name\n"
        "    desiredStatus\n"
        "    machineId\n"
        "    runtime {\n"
        "      uptimeInSeconds\n"
        "      ports { ip isIpPublic privatePort publicPort type }\n"
        "    }\n"
        "  }\n"
        "}"
    )
    data = gql(query, api_key)
    pod = data.get("pod")
    if pod is None:
        raise RunPodError(f"No pod found with id {pod_id!r}.")
    return pod


def _extract_ssh(pod: Dict[str, Any]) -> Tuple[Optional[str], Optional[int]]:
    """Return (public_ip, public_port) for the private-22 mapping, if exposed."""
    runtime = pod.get("runtime") or {}
    ports = runtime.get("ports") or []
    for p in ports:
        if (
            int(p.get("privatePort") or 0) == 22
            and p.get("isIpPublic")
            and p.get("ip")
            and p.get("publicPort")
        ):
            return str(p["ip"]), int(p["publicPort"])
    return None, None


def _poll_ssh_endpoint(
    pod_id: str, api_key: str, timeout: int, interval: int
) -> Tuple[Optional[str], Optional[int]]:
    """Poll pod() until the public SSH (private port 22) endpoint appears."""
    print(f"[create] polling for public SSH endpoint (timeout {timeout}s) ...",
          file=sys.stderr)
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            pod = _query_pod(pod_id, api_key)
        except RunPodError as exc:
            print(f"[create]   (query retry: {exc})", file=sys.stderr)
            time.sleep(interval)
            continue
        host, port = _extract_ssh(pod)
        if host and port:
            print(f"[create] SSH ready: {host}:{port} "
                  f"(uptime {((pod.get('runtime') or {}).get('uptimeInSeconds'))}s)",
                  file=sys.stderr)
            return host, port
        status = pod.get("desiredStatus")
        print(f"[create]   status={status}, SSH not exposed yet; waiting "
              f"{interval}s ...", file=sys.stderr)
        time.sleep(interval)
    print("[create] timed out waiting for SSH endpoint; pod may still be "
          "starting. Check with `status`.", file=sys.stderr)
    return None, None


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
def cmd_status(args: argparse.Namespace) -> int:
    api_key = resolve_api_key()
    pod = _query_pod(args.pod_id, api_key)
    runtime = pod.get("runtime") or {}
    host, port = _extract_ssh(pod)
    print(json.dumps({
        "id": pod.get("id"),
        "name": pod.get("name"),
        "desiredStatus": pod.get("desiredStatus"),
        "machineId": pod.get("machineId"),
        "uptimeInSeconds": runtime.get("uptimeInSeconds"),
        "ports": runtime.get("ports"),
        "ssh_host": host,
        "ssh_port": port,
    }, indent=2))
    return 0


# ---------------------------------------------------------------------------
# ssh
# ---------------------------------------------------------------------------
def cmd_ssh(args: argparse.Namespace) -> int:
    api_key = resolve_api_key()
    pod = _query_pod(args.pod_id, api_key)
    host, port = _extract_ssh(pod)
    if not (host and port):
        raise RunPodError(
            f"Pod {args.pod_id} has no public SSH endpoint yet "
            f"(status={pod.get('desiredStatus')}). Try again shortly."
        )
    key = os.path.join(_REPO_ROOT, "remote", "id_ed25519")
    print(f"export RUNPOD_SSH_HOST={host}")
    print(f"export RUNPOD_SSH_PORT={port}")
    print(f"ssh -i {key} -p {port} -o StrictHostKeyChecking=accept-new root@{host}")
    return 0


# ---------------------------------------------------------------------------
# terminate
# ---------------------------------------------------------------------------
def cmd_terminate(args: argparse.Namespace) -> int:
    api_key = resolve_api_key()
    mutation = (
        "mutation {\n"
        f"  podTerminate(input: {{podId: {_gql_str(args.pod_id)}}})\n"
        "}"
    )
    gql(mutation, api_key)
    print(f"[terminate] pod {args.pod_id} terminated.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="runpod_ctl.py",
        description="Self-contained RunPod GPU pod control for kvarn_bench "
                    "(stdlib only).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("create", help="provision a 1x RTX 4090 on-demand pod")
    c.add_argument("--gpu", default=DEFAULT_GPU, help="GPU type id")
    c.add_argument("--image", default=DEFAULT_IMAGE, help="container image tag")
    c.add_argument("--name", default=DEFAULT_NAME, help="pod name")
    c.add_argument("--cloud", default=DEFAULT_CLOUD,
                   choices=["COMMUNITY", "SECURE", "ALL"], help="cloud type")
    c.add_argument("--disk-gb", type=int, default=DEFAULT_DISK_GB,
                   dest="disk_gb", help="container disk GB")
    c.add_argument("--volume-gb", type=int, default=DEFAULT_VOLUME_GB,
                   dest="volume_gb", help="persistent volume GB (0 = none)")
    c.add_argument("--ports", default=DEFAULT_PORTS, help="exposed ports")
    c.add_argument("--min-vcpu", type=int, default=DEFAULT_VCPU, dest="min_vcpu")
    c.add_argument("--min-mem-gb", type=int, default=DEFAULT_MEM_GB, dest="min_mem_gb")
    c.add_argument("--pubkey", default=DEFAULT_PUBKEY_PATH,
                   help="path to the SSH public key to inject (PUBLIC_KEY env)")
    c.add_argument("--timeout", type=int, default=420,
                   help="seconds to poll for the SSH endpoint")
    c.add_argument("--poll-interval", type=int, default=10, dest="poll_interval",
                   help="seconds between status polls")
    c.add_argument("--dry-run", action="store_true",
                   help="print the GraphQL mutation and exit (no API call)")
    c.set_defaults(func=cmd_create)

    s = sub.add_parser("status", help="print pod status + runtime ports")
    s.add_argument("pod_id")
    s.set_defaults(func=cmd_status)

    h = sub.add_parser("ssh", help="print the ssh command for a pod")
    h.add_argument("pod_id")
    h.set_defaults(func=cmd_ssh)

    t = sub.add_parser("terminate", help="terminate (destroy) a pod")
    t.add_argument("pod_id")
    t.set_defaults(func=cmd_terminate)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except RunPodError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
