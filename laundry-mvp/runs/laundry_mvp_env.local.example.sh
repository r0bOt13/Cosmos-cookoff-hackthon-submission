#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

# Copy this file to:
#   scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh
# Then set real values once and source laundry_mvp_env.sh in each new shell.

export NEBIUS_HOST="YOUR_NEBIUS_HOST"
export NEBIUS_USER="YOUR_NEBIUS_USER"
export SSH_KEY_PATH="$HOME/.ssh/YOUR_SSH_KEY"
export NEBIUS_PREDICT_ROOT="/home/robot/cosmos-predict2.5"
export NEBIUS_PREDICT_VENV_ACTIVATE="/home/robot/cosmos-predict2.5/.venv/bin/activate"
export NEBIUS_TRANSFER_ROOT="/home/robot/cosmos-transfer2.5"
export NEBIUS_TRANSFER_VENV_ACTIVATE="/home/robot/cosmos-transfer2.5/.venv/bin/activate"

export HF_TOKEN="YOUR_HF_TOKEN"
export HF_DATASET_REPO="YOUR_HF_USER/YOUR_DATASET_REPO"

# Use host:port (without http://), e.g. 10.0.0.12:8000
export VLLM_ENDPOINT="YOUR_VLLM_HOST_PORT"
export VLLM_API_KEY="YOUR_VLLM_API_KEY"

# Demo split-VM overrides (recommended for demo_pipeline/*.sh):
# Predict + Transfer VM (SSH)
export DEMO_VM_HOST="YOUR_PREDICT_TRANSFER_VM_HOST"
export DEMO_VM_USER="YOUR_PREDICT_TRANSFER_VM_USER"
export DEMO_VM_SSH_KEY_PATH="$HOME/.ssh/YOUR_PREDICT_TRANSFER_VM_KEY"

# Reason2 VM (OpenAI-compatible endpoint auth)
export DEMO_REASON_VLLM_ENDPOINT="YOUR_REASON_VLLM_HOST_PORT"
export DEMO_REASON_VLLM_API_KEY="YOUR_REASON_VLLM_API_KEY"

# Optional demo-specific HF dataset repo override
export DEMO_HF_DATASET_REPO="YOUR_HF_USER/YOUR_DEMO_DATASET_REPO"
