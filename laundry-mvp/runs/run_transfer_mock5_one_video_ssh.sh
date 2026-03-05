#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

if [[ $# -lt 1 ]]; then
  cat <<'USAGE'
Usage:
  scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video_ssh.sh <SOURCE_VIDEO_URL>

Example:
  scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video_ssh.sh \
    "https://huggingface.co/datasets/r0bOt13/laundry-seed-videos/resolve/main/humanoids_batch7_text2video/laundry_seed_humanoid_batch7_01.mp4"
USAGE
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT_DIR"

CLI_NEBIUS_HOST="${NEBIUS_HOST:-}"
CLI_NEBIUS_USER="${NEBIUS_USER:-}"
CLI_SSH_KEY_PATH="${SSH_KEY_PATH:-}"
CLI_NEBIUS_TRANSFER_ROOT="${NEBIUS_TRANSFER_ROOT:-}"
CLI_NEBIUS_TRANSFER_VENV_ACTIVATE="${NEBIUS_TRANSFER_VENV_ACTIVATE:-}"

source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh

# Preserve explicit command-line env overrides after local env sourcing.
if [[ -n "$CLI_NEBIUS_HOST" ]]; then export NEBIUS_HOST="$CLI_NEBIUS_HOST"; fi
if [[ -n "$CLI_NEBIUS_USER" ]]; then export NEBIUS_USER="$CLI_NEBIUS_USER"; fi
if [[ -n "$CLI_SSH_KEY_PATH" ]]; then export SSH_KEY_PATH="$CLI_SSH_KEY_PATH"; fi
if [[ -n "$CLI_NEBIUS_TRANSFER_ROOT" ]]; then export NEBIUS_TRANSFER_ROOT="$CLI_NEBIUS_TRANSFER_ROOT"; fi
if [[ -n "$CLI_NEBIUS_TRANSFER_VENV_ACTIVATE" ]]; then
  export NEBIUS_TRANSFER_VENV_ACTIVATE="$CLI_NEBIUS_TRANSFER_VENV_ACTIVATE"
fi

laundry_mvp_env_check

SOURCE_URL="$(printf '%s' "$1" | tr -d '[:space:]')"
if [[ -z "$SOURCE_URL" ]]; then
  echo "ERROR: SOURCE_VIDEO_URL is empty after whitespace normalization."
  exit 1
fi

if [[ -z "${SSH_KEY_PATH:-}" ]]; then
  echo "ERROR: SSH_KEY_PATH is not set."
  exit 1
fi
if [[ ! -f "$SSH_KEY_PATH" ]]; then
  echo "ERROR: SSH key file not found at SSH_KEY_PATH=$SSH_KEY_PATH"
  exit 1
fi
BASE_NAME="$(basename "${SOURCE_URL%%\?*}")"
BASE_STEM="${BASE_NAME%.mp4}"

if [[ -z "${NEBIUS_TRANSFER_ROOT:-}" ]]; then
  export NEBIUS_TRANSFER_ROOT="/home/robot/cosmois/cosmos-transfer2.5"
fi
if [[ -z "${NEBIUS_TRANSFER_VENV_ACTIVATE:-}" ]]; then
  export NEBIUS_TRANSFER_VENV_ACTIVATE="/home/robot/cosmois/cosmos-transfer2.5/.venv/bin/activate"
fi

INPUT_DIR="scripts/examples/laundry-mvp/data/transfer25_inputs/mock5_${BASE_STEM}"
RUN_OUT="scripts/examples/laundry-mvp/outputs/transfer_runs/mock5_${BASE_STEM}_ssh"
GEN_OUT="scripts/examples/laundry-mvp/generated_videos/transfer_mock5_${BASE_STEM}"

python scripts/examples/laundry-mvp/transfer/build_transfer_mock_inputs.py \
  --source-video-url "$SOURCE_URL" \
  --output-dir "$INPUT_DIR" \
  --name-prefix "laundry_transfer_${BASE_STEM}"

python scripts/examples/laundry-mvp/transfer/generate_transfer_videos.py \
  --mode ssh \
  --ssh-host "$NEBIUS_HOST" \
  --ssh-user "$NEBIUS_USER" \
  --ssh-key "$SSH_KEY_PATH" \
  --remote-transfer-root "$NEBIUS_TRANSFER_ROOT" \
  --remote-venv-activate "$NEBIUS_TRANSFER_VENV_ACTIVATE" \
  --input-dir "$INPUT_DIR" \
  --run-output-root "$RUN_OUT" \
  --output-dir "$GEN_OUT" \
  --overwrite \
  --stream-remote-logs

echo "Generated transfer videos:"
ls -1 "$GEN_OUT"/*.mp4
