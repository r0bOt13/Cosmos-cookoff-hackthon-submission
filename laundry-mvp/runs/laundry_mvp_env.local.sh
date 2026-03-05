#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

# Copy this file to:
#   scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh
# Then set real values once and source laundry_mvp_env.sh in each new shell.

export NEBIUS_HOST="89.169.115.252"
export NEBIUS_USER="robot"
export SSH_KEY_PATH="$(realpath ../../nebius_ssh)"
export NEBIUS_PREDICT_ROOT="/home/robot/cosmois/cosmos-predict2.5"
export NEBIUS_PREDICT_VENV_ACTIVATE="/home/robot/cosmois/cosmos-predict2.5/.venv/bin/activate"
export NEBIUS_TRANSFER_ROOT="/home/robot/cosmois/cosmos-transfer2.5"
export NEBIUS_TRANSFER_VENV_ACTIVATE="/home/robot/cosmois/cosmos-transfer2.5/.venv/bin/activate"

export HF_TOKEN=""
export HF_DATASET_REPO="r0bOt13/laundry-seed-videos"

# Use host:port (without http://), e.g. 10.0.0.12:8000
export VLLM_ENDPOINT="89.169.123.178:8000"
export VLLM_API_KEY=""

# Demo split-VM overrides (used by demo_pipeline/demo_env.sh)
# Predict + Transfer VM (SSH)
export DEMO_VM_HOST="$NEBIUS_HOST"
export DEMO_VM_USER="$NEBIUS_USER"
export DEMO_VM_SSH_KEY_PATH="$SSH_KEY_PATH"

# Reason2 VM endpoint credentials
export DEMO_REASON_VLLM_ENDPOINT="$VLLM_ENDPOINT"
export DEMO_REASON_VLLM_API_KEY="$VLLM_API_KEY"

# Optional demo-specific HF dataset repo
export DEMO_HF_DATASET_REPO="$HF_DATASET_REPO"
