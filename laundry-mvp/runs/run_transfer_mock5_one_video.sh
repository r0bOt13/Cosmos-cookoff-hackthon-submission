#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

if [[ $# -lt 2 ]]; then
  cat <<'USAGE'
Usage:
  scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video.sh <SOURCE_VIDEO_MP4> <TRANSFER_ROOT>

Example:
  scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video.sh \
    scripts/examples/laundry-mvp/generated_videos/humanoids_batch7_text2video/laundry_seed_humanoid_batch7_01.mp4 \
    /home/ubuntu/cosmos-transfer2.5
USAGE
  exit 1
fi

SOURCE_VIDEO="$1"
TRANSFER_ROOT="$2"
BASE_NAME="$(basename "${SOURCE_VIDEO%.mp4}")"

INPUT_DIR="scripts/examples/laundry-mvp/data/transfer25_inputs/mock5_${BASE_NAME}"
RUN_OUT="scripts/examples/laundry-mvp/outputs/transfer_runs/mock5_${BASE_NAME}"
GEN_OUT="scripts/examples/laundry-mvp/generated_videos/transfer_mock5_${BASE_NAME}"

python scripts/examples/laundry-mvp/transfer/build_transfer_mock_inputs.py \
  --source-video "$SOURCE_VIDEO" \
  --output-dir "$INPUT_DIR" \
  --name-prefix "laundry_transfer_${BASE_NAME}"

python scripts/examples/laundry-mvp/transfer/run_transfer_videos.py \
  --transfer-root "$TRANSFER_ROOT" \
  --input-dir "$INPUT_DIR" \
  --run-output-root "$RUN_OUT" \
  --output-dir "$GEN_OUT" \
  --overwrite

echo "Mock transfer outputs:"
ls -1 "$GEN_OUT"/*.mp4
