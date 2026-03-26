#!/usr/bin/env bash
# Run IPPO execution training twice: TWAP action space, then VWAP action space.
# Both runs log to Weights & Biases (same project by default; distinguish runs via WANDB_NAME).
#
# Usage:
#   export ENTITY=jneuer                    # your W&B entity (username or team)
#   export PROJECT=jaxmarl-exec-twap-vwap   # optional; default below
#   ./scripts/run_twap_vwap_wandb.sh
#
# Extra Hydra overrides (timesteps, envs, etc.):
#   ./scripts/run_twap_vwap_wandb.sh TOTAL_TIMESTEPS=20000 NUM_ENVS=16
#
# Optional:
#   export JAX_PLATFORMS=cpu
#   wandb login

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

if [[ -z "${ENTITY:-}" ]]; then
  echo "Error: set ENTITY to your W&B username or team (same as in the training YAML)."
  echo "  export ENTITY=jneuer"
  exit 1
fi

PROJECT="${PROJECT:-jaxmarl-exec-twap-vwap}"
WANDB_MODE="${WANDB_MODE:-online}"

# Optional: override for run naming only; the actual model selection is via Hydra key NETWORK_TYPE.
# Examples:
#   NETWORK_TYPE=rnn ./scripts/run_twap_vwap_wandb.sh
#   NETWORK_TYPE=mlp ./scripts/run_twap_vwap_wandb.sh
ARCH_TAG="${ARCH_TAG:-${NETWORK_TYPE:-rnn}}"

TWAP_ENV="${ROOT}/config/env_configs/exec_debug_twap.json"
VWAP_ENV="${ROOT}/config/env_configs/exec_debug_fixed_quants_complex.json"

run_one() {
  local label="$1"
  local env_config="$2"
  shift 2
  # WANDB_NAME is read by the wandb client so runs are easy to tell apart in the UI.
  export WANDB_NAME="${label}_${ARCH_TAG}_$(date +%Y%m%d_%H%M%S)"
  echo "========== Starting: ${label} (ENV_CONFIG=${env_config}) =========="
  python3 "${ROOT}/gymnax_exchange/jaxrl/MARL/ippo_rnn_JAXMARL.py" \
    ENTITY="${ENTITY}" \
    PROJECT="${PROJECT}" \
    NETWORK_TYPE="${ARCH_TAG}" \
    WANDB_MODE="${WANDB_MODE}" \
    SWEEP_PARAMETERS=null \
    ENV_CONFIG="${env_config}" \
    "$@"
}

run_one "twap_hold_buy" "${TWAP_ENV}" "$@"
run_one "vwap_hold_buy" "${VWAP_ENV}" "$@"

echo "Done. Open https://wandb.ai/${ENTITY}/${PROJECT}"
