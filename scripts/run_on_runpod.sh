#!/usr/bin/env bash
#
# One-command end-to-end RunPod run for the KVarN benchmark suite.
#
#   create a GPU pod -> sync this repo -> run the benchmark -> pull results -> terminate.
#
# Usage:
#   scripts/run_on_runpod.sh                 # RTX 4090 secure cloud, full run, auto-terminate
#   scripts/run_on_runpod.sh --keep          # leave the pod running afterwards (don't terminate)
#   scripts/run_on_runpod.sh --gpu "NVIDIA A100 80GB PCIe" --cloud ALL
#   RUNPOD_API_KEY=... scripts/run_on_runpod.sh   # key via env (else read from ~/.runpod_key)
#
# Requires: python3, ssh, tar  (no rsync needed). API key in $RUNPOD_API_KEY or ~/.runpod_key.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GPU="NVIDIA GeForce RTX 4090"
CLOUD="SECURE"
KEEP=0
# Pod resource footprint (lower these to fit busier/community machines if the
# provisioner returns "machine does not have the resources to deploy your pod").
VCPU=4
MEMGB=20
DISKGB=40
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu)     GPU="$2"; shift 2 ;;
    --cloud)   CLOUD="$2"; shift 2 ;;
    --vcpu)    VCPU="$2"; shift 2 ;;
    --mem-gb)  MEMGB="$2"; shift 2 ;;
    --disk-gb) DISKGB="$2"; shift 2 ;;
    --keep)    KEEP=1; shift ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

KEYFILE="$REPO_ROOT/remote/id_ed25519"
PUBKEY="$KEYFILE.pub"
if [ ! -f "$KEYFILE" ]; then
  echo "[setup] generating ephemeral SSH keypair at remote/ ..."
  mkdir -p "$REPO_ROOT/remote"
  ssh-keygen -t ed25519 -N "" -C "kvqbench-runpod" -f "$KEYFILE" -q
  chmod 600 "$KEYFILE"
fi

echo "[1/5] provisioning pod: $GPU ($CLOUD) [${VCPU}vCPU/${MEMGB}GB/${DISKGB}GB] ..."
CREATE_OUT="$(python3 scripts/runpod_ctl.py create --gpu "$GPU" --cloud "$CLOUD" \
  --min-vcpu "$VCPU" --min-mem-gb "$MEMGB" --disk-gb "$DISKGB")"
echo "$CREATE_OUT"
POD_ID="$(echo "$CREATE_OUT"  | sed -n 's/^POD_ID=//p')"
HOST="$(echo "$CREATE_OUT"    | sed -n 's/^export RUNPOD_SSH_HOST=//p')"
PORT="$(echo "$CREATE_OUT"    | sed -n 's/^export RUNPOD_SSH_PORT=//p')"
if [ -z "$POD_ID" ] || [ -z "$HOST" ] || [ -z "$PORT" ]; then
  echo "ERROR: failed to provision a pod (no SSH endpoint)." >&2
  [ -n "${POD_ID:-}" ] && python3 scripts/runpod_ctl.py terminate "$POD_ID" || true
  exit 1
fi

cleanup() {
  if [ "$KEEP" -eq 1 ]; then
    echo "[--keep] pod left running: $POD_ID  (ssh -i remote/id_ed25519 -p $PORT root@$HOST)"
    echo "         terminate later with: python3 scripts/runpod_ctl.py terminate $POD_ID"
  else
    echo "[5/5] terminating pod $POD_ID ..."
    python3 scripts/runpod_ctl.py terminate "$POD_ID" || true
  fi
}
trap cleanup EXIT

SSH=(ssh -i "$KEYFILE" -p "$PORT" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -o ServerAliveInterval=15)

echo "[2/5] syncing repo to pod (tar over ssh) ..."
tar czf - \
  --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='.venv' \
  --exclude='results/*.json' --exclude='results/*.png' --exclude='results/*.log' \
  --exclude='results/DONE' --exclude='./remote' \
  . | "${SSH[@]}" root@"$HOST" 'mkdir -p /workspace/kvqbench/results && tar xzf - -C /workspace/kvqbench'

echo "[3/5] running benchmark on the pod (smoke -> full -> real + plots) ..."
"${SSH[@]}" root@"$HOST" 'cd /workspace/kvqbench && bash scripts/remote_run.sh'

echo "[4/5] pulling results back to results/ ..."
"${SSH[@]}" root@"$HOST" 'cd /workspace/kvqbench && tar czf - results' | tar xzf -

echo "[ok] done. Results + figures are in $REPO_ROOT/results/"
ls -1 results/*.json results/*.png 2>/dev/null || true
# cleanup() runs on EXIT (terminates the pod unless --keep)
