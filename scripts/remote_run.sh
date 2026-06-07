#!/usr/bin/env bash
# remote_run.sh — run the kvqbench suite ON a RunPod pod.
#
# Sequence:
#   1. print GPU + torch/CUDA versions (diagnostics)
#   2. pip-install requirements.txt (+ optional transformers/matplotlib/accelerate)
#   3. run a fast smoke test (python run_all.py --smoke)
#   4. on smoke success: full run  python run_all.py --experiments 1,2,3,4
#   5. attempt the --real run if a model is reachable (never fatal)
#
# Everything is logged to results/remote_run.log (tee'd to stdout). Designed to
# be rsync'd to the pod alongside the repo and invoked from the repo root:
#
#   bash scripts/remote_run.sh
#
# Environment knobs (all optional):
#   QBENCH_PYTHON     python interpreter (default: python3)
#   QBENCH_NO_REAL=1  skip the real-KV capture stage entirely
#   QBENCH_EXPERIMENTS  comma list for the full run (default: 1,2,3,4)
#   QBENCH_SEED       seed forwarded to run_all.py (default: 0)
#   HF_TOKEN          HuggingFace token (exported for gated models, optional)

set -euo pipefail

# ---------------------------------------------------------------------------
# Locate the repo root (this script lives in <root>/scripts/).
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"
cd "${ROOT_DIR}"

PY="${QBENCH_PYTHON:-python3}"
EXPERIMENTS="${QBENCH_EXPERIMENTS:-1,2,3,4}"
SEED="${QBENCH_SEED:-0}"

mkdir -p results
LOG="results/remote_run.log"
# tee all output (stdout+stderr) to the log from here on.
exec > >(tee -a "${LOG}") 2>&1

hr() { printf '%.0s=' {1..72}; printf '\n'; }
section() { echo; hr; echo "== $*"; hr; }

section "kvqbench remote run — $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "repo root : ${ROOT_DIR}"
echo "python    : ${PY} ($(${PY} --version 2>&1))"
echo "experiments (full): ${EXPERIMENTS}"
echo "seed             : ${SEED}"

# ---------------------------------------------------------------------------
# 1) GPU + torch/CUDA diagnostics
# ---------------------------------------------------------------------------
section "GPU diagnostics"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || echo "WARN: nvidia-smi failed (continuing; CPU fallback works)."
else
  echo "WARN: nvidia-smi not found — running CPU-only (timings will be flagged unreliable)."
fi

# ---------------------------------------------------------------------------
# 2) install dependencies
# ---------------------------------------------------------------------------
section "Install dependencies"
${PY} -m pip install --upgrade pip
# Core requirements (torch is preinstalled on runpod/pytorch images; pip is a no-op there).
${PY} -m pip install -r requirements.txt

# Optional extras — best-effort, never fatal (suite degrades gracefully).
# NOTE: transformers MUST be <5 for the runpod/pytorch torch-2.4 image; transformers 5.x
# fails to import model classes ("Could not import module 'Qwen2ForCausalLM'") on torch 2.4.
echo "Installing optional extras (transformers<5, accelerate, matplotlib) — non-fatal..."
${PY} -m pip install "transformers>=4.51,<5" "accelerate>=0.30" "matplotlib>=3.7" safetensors \
  || echo "WARN: optional extras failed to install; --real / --plots will degrade gracefully."

section "Resolved versions"
${PY} - <<'PYEOF'
import importlib
def ver(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "unknown")
    except Exception as e:
        return f"(not installed: {type(e).__name__})"
import torch
print("torch          :", torch.__version__)
print("torch.cuda     :", torch.version.cuda)
print("cuda available :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu            :", torch.cuda.get_device_name(0))
    p = torch.cuda.get_device_properties(0)
    print("gpu mem (GB)   :", round(p.total_memory/1024**3, 2), " cc", f"{p.major}.{p.minor}")
print("numpy          :", ver("numpy"))
print("transformers   :", ver("transformers"))
print("accelerate     :", ver("accelerate"))
print("matplotlib     :", ver("matplotlib"))
PYEOF

# ---------------------------------------------------------------------------
# 3) smoke test (must pass before the full run)
# ---------------------------------------------------------------------------
section "Smoke test (python run_all.py --smoke)"
if ! ${PY} run_all.py --smoke --seed "${SEED}" --out results/; then
  echo "ERROR: smoke test failed — aborting before the full run."
  exit 1
fi
echo "Smoke test PASSED."

# Deep-dive smoke: exercise the opt-in KVarN ablation module + exp4's
# fused-dequant / Sinkhorn-convergence sub-protocols (NOT part of the neutral
# suite). Non-fatal — a failure here must not block the neutral run.
section "Deep-dive smoke (python run_all.py --smoke --kvarn-deepdive)"
${PY} run_all.py --smoke --kvarn-deepdive --seed "${SEED}" --out results/ \
  && echo "Deep-dive smoke PASSED." \
  || echo "WARN: --kvarn-deepdive smoke failed (opt-in; neutral suite unaffected)."

# ---------------------------------------------------------------------------
# 4) full synthetic run
# ---------------------------------------------------------------------------
section "Full run (synthetic) — experiments ${EXPERIMENTS}"
${PY} run_all.py --experiments "${EXPERIMENTS}" --seed "${SEED}" --out results/ --plots

# ---------------------------------------------------------------------------
# 4b) multi-seed mean+/-CI leaderboard for the quality metrics (exp1,2).
#     Non-fatal: a failure here must not block the real-KV stage.
# ---------------------------------------------------------------------------
section "Multi-seed CI (exp1,2 over ${QBENCH_NSEEDS:-5} seeds)"
${PY} multi_seed_runner.py --n-seeds "${QBENCH_NSEEDS:-5}" --experiments 1,2 --out results/ \
  && echo "Multi-seed CI PASSED." \
  || echo "WARN: multi_seed_runner failed (CI leaderboard skipped)."

# ---------------------------------------------------------------------------
# 5) real-KV run (optional; never fatal)
# ---------------------------------------------------------------------------
if [[ "${QBENCH_NO_REAL:-0}" == "1" ]]; then
  echo "QBENCH_NO_REAL=1 set — skipping real-KV stage."
else
  section "Probe real-KV availability"
  REAL_OK=0
  if ${PY} - <<'PYEOF'
import sys
try:
    from kvqbench import data
    # one short forward; raises RuntimeError (clear msg) if unavailable.
    K, V = data.capture_real_kv(seqlen=128)
    print("real-KV probe OK:", tuple(K.shape))
    sys.exit(0)
except Exception as e:
    print(f"real-KV probe failed ({type(e).__name__}: {e})")
    sys.exit(3)
PYEOF
  then
    REAL_OK=1
  fi

  if [[ "${REAL_OK}" == "1" ]]; then
    section "Full run (real KV) — experiments ${EXPERIMENTS}"
    ${PY} run_all.py --experiments "${EXPERIMENTS}" --real --seed "${SEED}" --out results/ --plots \
      || echo "WARN: real-KV run errored; synthetic results remain valid."
  else
    echo "Skipping real-KV run (model/transformers unavailable). Synthetic results are complete."
  fi
fi

# ---------------------------------------------------------------------------
# done
# ---------------------------------------------------------------------------
section "Done"
echo "Results in: ${ROOT_DIR}/results/"
ls -la results/ || true
echo "Suite-wide summary (results/summary.json):"
${PY} - <<'PYEOF'
import json, os
p = "results/summary.json"
if os.path.exists(p):
    with open(p) as fh:
        s = json.load(fh)
    dq = s.get("data_quality", {}) or {}
    rk = s.get("rankings", {}) or {}
    n_metrics = sum(len(m) for m in rk.values() if isinstance(m, dict))
    print("  data_quality all_passed:", dq.get("all_passed"),
          f"({dq.get('n_passed')}/{dq.get('n_flags')} flags)")
    print("  leaderboard metrics    :", n_metrics,
          "across", len(rk), "experiment(s)")
else:
    print("  (summary.json not found)")
PYEOF
