#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

INPUT_JSONL="${1:-scripts/examples/laundry-mvp/data/base_episodes_generated_seeds.jsonl}"
WORK_DIR="${2:-scripts/examples/laundry-mvp/outputs/pipeline_seed2_live}"
MODEL="${3:-nvidia/Cosmos-Reason2-8B}"

if [[ -z "${VLLM_ENDPOINT:-}" ]]; then
  echo "Missing VLLM_ENDPOINT"
  exit 1
fi

if [[ -z "${VLLM_API_KEY:-}" ]]; then
  echo "Missing VLLM_API_KEY"
  exit 1
fi

if rg -n "REPLACE_WITH_GENERATED_VIDEO_URL" "$INPUT_JSONL" >/dev/null; then
  echo "Manifest still has placeholder video URLs: $INPUT_JSONL"
  exit 1
fi

python scripts/examples/laundry-mvp/pipeline/orchestrate_mvp.py \
  --input-jsonl "$INPUT_JSONL" \
  --work-dir "$WORK_DIR" \
  --endpoint "http://${VLLM_ENDPOINT}/v1/chat/completions" \
  --api-key "$VLLM_API_KEY" \
  --model "$MODEL"
