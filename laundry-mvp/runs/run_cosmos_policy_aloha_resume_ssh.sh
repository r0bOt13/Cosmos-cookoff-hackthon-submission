#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'USAGE'
Usage:
  scripts/examples/laundry-mvp/runs/run_cosmos_policy_aloha_resume_ssh.sh [--print-only]

Environment:
  NEBIUS_HOST                 Required SSH host
  NEBIUS_USER                 Required SSH user
  SSH_KEY_PATH                Required SSH private key path
  NEBIUS_POLICY_ROOT          Optional, default: /home/robot/cosmos-policy
  NEBIUS_POLICY_EXPERIMENT    Optional stock experiment override
  NEBIUS_POLICY_MASTER_PORT   Optional, default: 12341

Behavior:
  Runs Cosmos Policy stock ALOHA training command on VM with single-worker
  Hydra append overrides to bypass dataloader worker/collation issues.
USAGE
  exit 0
fi

PRINT_ONLY=false
if [[ "${1:-}" == "--print-only" ]]; then
  PRINT_ONLY=true
fi

ROOT_DIR="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT_DIR"

if [[ -f scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh ]]; then
  # shellcheck source=/dev/null
  source scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh
fi

: "${NEBIUS_POLICY_ROOT:=/home/robot/cosmos-policy}"
: "${NEBIUS_POLICY_MASTER_PORT:=12341}"
: "${NEBIUS_POLICY_EXPERIMENT:=cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80}"

if [[ -z "${NEBIUS_HOST:-}" || -z "${NEBIUS_USER:-}" || -z "${SSH_KEY_PATH:-}" ]]; then
  echo "ERROR: missing one or more required env vars: NEBIUS_HOST NEBIUS_USER SSH_KEY_PATH"
  exit 1
fi
if [[ ! -f "${SSH_KEY_PATH}" ]]; then
  echo "ERROR: SSH key file not found at SSH_KEY_PATH=${SSH_KEY_PATH}"
  exit 1
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
cd "${NEBIUS_POLICY_ROOT}"
uv run --extra cu128 --group aloha --python 3.10 \\
torchrun --nproc_per_node=1 --master_port="${NEBIUS_POLICY_MASTER_PORT}" -m cosmos_policy.scripts.train \\
--config=cosmos_policy/config/config.py -- \\
experiment="${NEBIUS_POLICY_EXPERIMENT}" \\
+dataloader_train.dataloader.num_workers=0 \\
+dataloader_train.dataloader.persistent_workers=false \\
+dataloader_train.dataloader.pin_memory=false \\
+dataloader_train.dataloader.prefetch_factor=null \\
+dataloader_val.dataloader.num_workers=0 \\
+dataloader_val.dataloader.persistent_workers=false \\
+dataloader_val.dataloader.pin_memory=false \\
+dataloader_val.dataloader.prefetch_factor=null
EOF
)

echo "Remote command:"
echo "----------------------------------------"
echo "${REMOTE_CMD}"
echo "----------------------------------------"

if [[ "${PRINT_ONLY}" == "true" ]]; then
  exit 0
fi

ssh -i "${SSH_KEY_PATH}" -o StrictHostKeyChecking=no "${NEBIUS_USER}@${NEBIUS_HOST}" "${REMOTE_CMD}"
