#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT_DIR"

source scripts/examples/laundry-mvp/demo_pipeline/demo_env.sh
laundry_mvp_demo_env_check

if [[ -z "${NEBIUS_PREDICT_ROOT:-}" ]]; then
  echo "ERROR: NEBIUS_PREDICT_ROOT is not set."
  echo "Set it in scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh"
  exit 1
fi

DEMO_ID="${DEMO_ID:-demo_$(date -u +%Y%m%d_%H%M%S)}"
HF_DATASET_REPO="${HF_DATASET_REPO:-r0bOt13/laundry-seed-videos}"
DEMO_PROMPT_JSON="${DEMO_PROMPT_JSON:-scripts/examples/laundry-mvp/demo_pipeline/prompts/demo_laundry_seed_humanoid_batch7_01_text2world.json}"

if [[ ! -f "$DEMO_PROMPT_JSON" ]]; then
  echo "ERROR: prompt json not found: $DEMO_PROMPT_JSON"
  exit 1
fi

PROMPT_NAME="$(python -c 'import json,sys;print(json.load(open(sys.argv[1], encoding="utf-8"))["name"])' "$DEMO_PROMPT_JSON")"

PREDICT_OUT_DIR="scripts/examples/laundry-mvp/generated_videos/demo_pipeline/${DEMO_ID}/base"
PREDICT_RUN_DIR="scripts/examples/laundry-mvp/outputs/predict_runs/${DEMO_ID}"
HF_BASE_PREFIX="demo_videos/${DEMO_ID}/base"
BASE_VIDEO_URL="https://huggingface.co/datasets/${HF_DATASET_REPO}/resolve/main/${HF_BASE_PREFIX}/${PROMPT_NAME}.mp4"
STATE_FILE="scripts/examples/laundry-mvp/demo_pipeline/.demo_state.env"

python scripts/examples/laundry-mvp/predict/generate_predict_videos.py \
  --mode ssh \
  --endpoint "$NEBIUS_HOST" \
  --api-key "$SSH_KEY_PATH" \
  --ssh-user "$NEBIUS_USER" \
  --remote-predict-root "$NEBIUS_PREDICT_ROOT" \
  --remote-venv-activate "${NEBIUS_PREDICT_VENV_ACTIVATE:-}" \
  --input-json "$DEMO_PROMPT_JSON" \
  --predict-output-root "$PREDICT_RUN_DIR" \
  --output-dir "$PREDICT_OUT_DIR" \
  --overwrite \
  --stream-remote-logs

python scripts/examples/laundry-mvp/hosting/upload_videos_to_hf_dataset.py \
  --local-dir "$PREDICT_OUT_DIR" \
  --repo-id "$HF_DATASET_REPO" \
  --repo-type dataset \
  --path-in-repo "$HF_BASE_PREFIX" \
  --recursive

cat > "$STATE_FILE" <<EOF
export DEMO_ID="$DEMO_ID"
export HF_DATASET_REPO="$HF_DATASET_REPO"
export DEMO_PROMPT_JSON="$DEMO_PROMPT_JSON"
export PROMPT_NAME="$PROMPT_NAME"
export PREDICT_OUT_DIR="$PREDICT_OUT_DIR"
export PREDICT_RUN_DIR="$PREDICT_RUN_DIR"
export HF_BASE_PREFIX="$HF_BASE_PREFIX"
export HF_TRANSFER_PREFIX="demo_videos/${DEMO_ID}/transfer"
export BASE_VIDEO_URL="$BASE_VIDEO_URL"
EOF

echo "Done."
echo "Base video URL: $BASE_VIDEO_URL"
echo "State file: $STATE_FILE"
