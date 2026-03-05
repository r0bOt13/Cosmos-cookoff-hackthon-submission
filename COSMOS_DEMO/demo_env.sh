#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

# Source this file for demo runs:
#   source scripts/examples/laundry-mvp/demo_pipeline/demo_env.sh

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Use: source scripts/examples/laundry-mvp/demo_pipeline/demo_env.sh"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT_DIR"

# Load shared laundry env first.
# shellcheck source=/dev/null
source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh

# Demo-specific split VM vars:
# - DEMO_VM_* drives Predict/Transfer SSH execution
# - DEMO_REASON_* drives Reason2 endpoint auth
if [[ -n "${DEMO_VM_HOST:-}" ]]; then
  export NEBIUS_HOST="89.169.120.197"
fi
if [[ -n "${DEMO_VM_USER:-}" ]]; then
  export NEBIUS_USER="robot"
fi
if [[ -n "${DEMO_VM_SSH_KEY_PATH:-}" ]]; then
  export SSH_KEY_PATH="/home/robot/Projects/cosmos/nebius_ssh"
fi

if [[ -n "${DEMO_REASON_VLLM_ENDPOINT:-}" ]]; then
  export VLLM_ENDPOINT="89.169.123.178:8000"
fi
if [[ -n "${DEMO_REASON_VLLM_API_KEY:-}" ]]; then
  export VLLM_API_KEY="8GnZnTiFyvVLB7Zo"
fi

if [[ -n "${DEMO_HF_DATASET_REPO:-}" ]]; then
  export HF_DATASET_REPO="r0bOt13/laundry-seed-videos"
fi

laundry_mvp_demo_env_check() {
  local missing=()
  local required=(
    NEBIUS_HOST
    NEBIUS_USER
    SSH_KEY_PATH
    NEBIUS_PREDICT_ROOT
    NEBIUS_TRANSFER_ROOT
    HF_TOKEN
    HF_DATASET_REPO
    VLLM_ENDPOINT
    VLLM_API_KEY
  )

  for key in "${required[@]}"; do
    if [[ -z "${!key:-}" ]]; then
      missing+=("${key}")
    fi
  done

  if (( ${#missing[@]} > 0 )); then
    echo "Laundry demo env missing: ${missing[*]}"
    return 1
  fi

  echo "Laundry demo env OK (split VM ready)"
  return 0
}

echo "Loaded demo env shim (supports DEMO_VM_* and DEMO_REASON_* overrides)."
echo "Run: laundry_mvp_demo_env_check"
