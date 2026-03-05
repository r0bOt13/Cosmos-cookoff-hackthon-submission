#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT_DIR"

source scripts/examples/laundry-mvp/demo_pipeline/demo_env.sh
laundry_mvp_demo_env_check

STATE_FILE="scripts/examples/laundry-mvp/demo_pipeline/.demo_state.env"
if [[ ! -f "$STATE_FILE" ]]; then
  echo "ERROR: missing $STATE_FILE. Run 01_predict_and_upload.sh first."
  exit 1
fi

# shellcheck source=/dev/null
source "$STATE_FILE"

ENDPOINT_URL="http://$VLLM_ENDPOINT/v1/chat/completions"

BASE_REASON_DIR="scripts/examples/laundry-mvp/outputs/reason_batch/${DEMO_ID}_base_hf_demo"
RAW_BASE_DIR="scripts/examples/laundry-mvp/outputs/reason_raw/${DEMO_ID}/base"
RAW_TRANSFER_DIR="scripts/examples/laundry-mvp/outputs/reason_raw/${DEMO_ID}/transfer"
TRANSFER_REASON_DIR="scripts/examples/laundry-mvp/outputs/reason_batch/${DEMO_ID}_transfer_hf_demo"

mkdir -p "$RAW_BASE_DIR" "$RAW_TRANSFER_DIR"

python scripts/examples/laundry-mvp/runs/run_batch_hf_folder_reason.py \
  --repo-id "$HF_DATASET_REPO" \
  --from-hf \
  --hf-prefix "$HF_BASE_PREFIX" \
  --work-dir "$BASE_REASON_DIR" \
  --endpoint "$ENDPOINT_URL" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B \
  --min-quality 2 \
  --stream

python scripts/examples/laundry-mvp/curation/run_reason2_raw.py \
  --video-url "$BASE_VIDEO_URL" \
  --output-json "$RAW_BASE_DIR/${PROMPT_NAME}.json" \
  --endpoint "$ENDPOINT_URL" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B

scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video_ssh.sh "$BASE_VIDEO_URL"

TRANSFER_LOCAL_DIR="scripts/examples/laundry-mvp/generated_videos/transfer_mock5_${PROMPT_NAME}"
if [[ ! -d "$TRANSFER_LOCAL_DIR" ]]; then
  echo "ERROR: transfer output not found: $TRANSFER_LOCAL_DIR"
  exit 1
fi

python scripts/examples/laundry-mvp/hosting/upload_videos_to_hf_dataset.py \
  --local-dir "$TRANSFER_LOCAL_DIR" \
  --repo-id "$HF_DATASET_REPO" \
  --repo-type dataset \
  --path-in-repo "$HF_TRANSFER_PREFIX" \
  --recursive

python scripts/examples/laundry-mvp/runs/run_batch_hf_folder_reason.py \
  --repo-id "$HF_DATASET_REPO" \
  --from-hf \
  --hf-prefix "$HF_TRANSFER_PREFIX" \
  --work-dir "$TRANSFER_REASON_DIR" \
  --endpoint "$ENDPOINT_URL" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B \
  --min-quality 2 \
  --stream

for mp4 in "$TRANSFER_LOCAL_DIR"/*.mp4; do
  name="$(basename "$mp4" .mp4)"
  url="https://huggingface.co/datasets/${HF_DATASET_REPO}/resolve/main/${HF_TRANSFER_PREFIX}/$(basename "$mp4")"
  python scripts/examples/laundry-mvp/curation/run_reason2_raw.py \
    --video-url "$url" \
    --output-json "$RAW_TRANSFER_DIR/${name}.json" \
    --endpoint "$ENDPOINT_URL" \
    --api-key "$VLLM_API_KEY" \
    --model nvidia/Cosmos-Reason2-8B
done

cat > "$STATE_FILE" <<EOF
export DEMO_ID="$DEMO_ID"
export HF_DATASET_REPO="$HF_DATASET_REPO"
export DEMO_PROMPT_JSON="$DEMO_PROMPT_JSON"
export PROMPT_NAME="$PROMPT_NAME"
export PREDICT_OUT_DIR="$PREDICT_OUT_DIR"
export PREDICT_RUN_DIR="$PREDICT_RUN_DIR"
export HF_BASE_PREFIX="$HF_BASE_PREFIX"
export HF_TRANSFER_PREFIX="$HF_TRANSFER_PREFIX"
export BASE_VIDEO_URL="$BASE_VIDEO_URL"
export BASE_REASON_DIR="$BASE_REASON_DIR"
export TRANSFER_LOCAL_DIR="$TRANSFER_LOCAL_DIR"
export TRANSFER_REASON_DIR="$TRANSFER_REASON_DIR"
export RAW_BASE_DIR="$RAW_BASE_DIR"
export RAW_TRANSFER_DIR="$RAW_TRANSFER_DIR"
EOF

echo "Done."
echo "Base curated: $BASE_REASON_DIR"
echo "Transfer curated: $TRANSFER_REASON_DIR"
echo "Raw Reason outputs: $RAW_BASE_DIR and $RAW_TRANSFER_DIR"
