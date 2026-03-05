#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${ROOT_DIR}"

source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh
laundry_mvp_env_check

python scripts/examples/laundry-mvp/predict/build_humanoid_batch_from_scene.py \
  --config scripts/examples/laundry-mvp/configs/humanoid_batch4_scene.json \
  --output-dir scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch4 \
  --overwrite

python scripts/examples/laundry-mvp/predict/generate_predict_videos.py \
  --mode ssh \
  --ssh-host "${NEBIUS_HOST}" \
  --ssh-user "${NEBIUS_USER}" \
  --ssh-key "${SSH_KEY_PATH}" \
  --remote-predict-root /home/robot/cosmois/cosmos-predict2.5 \
  --remote-venv-activate /home/robot/cosmois/cosmos-predict2.5/.venv/bin/activate \
  --input-dir scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch4 \
  --output-dir scripts/examples/laundry-mvp/generated_videos/humanoids_batch4_canary4 \
  --overwrite \
  --stream-remote-logs
