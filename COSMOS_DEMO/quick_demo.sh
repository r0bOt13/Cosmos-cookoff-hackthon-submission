#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

# Quick demo pipeline:
# predict -> upload to HF -> transfer -> reason -> policy packaging

err() {
  echo "ERROR: $*" >&2
}

require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    err "Required command not found: $cmd"
    exit 1
  fi
}

run_step() {
  local name="$1"
  local timeout_sec="$2"
  shift 2

  echo ""
  echo "==> $name (timeout=${timeout_sec}s)"
  if ! timeout --foreground "${timeout_sec}s" "$@"; then
    local rc=$?
    if [[ $rc -eq 124 ]]; then
      err "$name timed out after ${timeout_sec}s"
      err "Check VM load/network and increase timeout env var if needed."
    else
      err "$name failed with exit code $rc"
    fi
    return "$rc"
  fi
}

check_ssh_connectivity() {
  echo "==> Checking SSH connectivity to $NEBIUS_USER@$NEBIUS_HOST"
  if ! timeout --foreground 20s ssh \
    -o BatchMode=yes \
    -o ConnectTimeout=10 \
    -i "$SSH_KEY_PATH" \
    "$NEBIUS_USER@$NEBIUS_HOST" \
    "echo ssh_ok" >/dev/null; then
    err "Cannot connect to SSH host: $NEBIUS_USER@$NEBIUS_HOST"
    err "Check NEBIUS_HOST/NEBIUS_USER/SSH_KEY_PATH and VM availability."
    exit 1
  fi
  echo "SSH connectivity OK"
}

check_reason_endpoint() {
  echo "==> Checking Reason endpoint connectivity to $VLLM_ENDPOINT"
  if ! python - "$VLLM_ENDPOINT" <<'PY'
import socket, sys
endpoint = sys.argv[1]
if ":" not in endpoint:
    print("bad_endpoint", file=sys.stderr)
    raise SystemExit(2)
host, port = endpoint.rsplit(":", 1)
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(8.0)
try:
    sock.connect((host, int(port)))
finally:
    sock.close()
PY
  then
    err "Cannot connect to Reason endpoint: $VLLM_ENDPOINT"
    err "Check VLLM_ENDPOINT/VLLM_API_KEY and Reason VM/service status."
    exit 1
  fi
  echo "Reason endpoint connectivity OK"
}

# Timeouts (override via env if needed)
PREDICT_TIMEOUT_SEC="${PREDICT_TIMEOUT_SEC:-7200}"
UPLOAD_TIMEOUT_SEC="${UPLOAD_TIMEOUT_SEC:-1800}"
TRANSFER_TIMEOUT_SEC="${TRANSFER_TIMEOUT_SEC:-7200}"
REASON_TIMEOUT_SEC="${REASON_TIMEOUT_SEC:-1800}"
POLICY_TIMEOUT_SEC="${POLICY_TIMEOUT_SEC:-600}"

# 0) Load env vars from local env file.
source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh

require_cmd timeout
require_cmd python
require_cmd jq
require_cmd ssh
require_cmd scp

if [[ -z "${NEBIUS_HOST:-}" || -z "${NEBIUS_USER:-}" || -z "${SSH_KEY_PATH:-}" ]]; then
  err "Missing SSH env vars. Run laundry_mvp_env_check and update local env file."
  exit 1
fi
if [[ ! -f "$SSH_KEY_PATH" ]]; then
  err "SSH key file not found: $SSH_KEY_PATH"
  exit 1
fi
if [[ -z "${VLLM_ENDPOINT:-}" || -z "${VLLM_API_KEY:-}" ]]; then
  err "Missing Reason endpoint vars VLLM_ENDPOINT/VLLM_API_KEY."
  exit 1
fi
if [[ -z "${HF_DATASET_REPO:-}" ]]; then
  err "Missing HF_DATASET_REPO."
  exit 1
fi

check_ssh_connectivity
check_reason_endpoint

# 1) Generate one Predict video from batch7 seed prompt (SSH mode to VM).
run_step "Predict one video" "$PREDICT_TIMEOUT_SEC" \
python scripts/examples/laundry-mvp/predict/generate_predict_videos.py \
  --mode ssh \
  --endpoint "$NEBIUS_HOST" \
  --api-key "$SSH_KEY_PATH" \
  --ssh-user "$NEBIUS_USER" \
  --remote-predict-root "$NEBIUS_PREDICT_ROOT" \
  --remote-venv-activate "$NEBIUS_PREDICT_VENV_ACTIVATE" \
  --input-json scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch7/laundry_seed_humanoid_batch7_01_text2world.json \
  --predict-output-root scripts/examples/laundry-mvp/outputs/predict_runs/one_video_demo \
  --output-dir scripts/examples/laundry-mvp/generated_videos/one_video_demo \
  --overwrite \
  --stream-remote-logs

# 2) Upload generated Predict video to HF.
run_step "Upload Predict video to HF" "$UPLOAD_TIMEOUT_SEC" \
python scripts/examples/laundry-mvp/hosting/upload_videos_to_hf_dataset.py \
  --local-dir scripts/examples/laundry-mvp/generated_videos/one_video_demo \
  --repo-id "$HF_DATASET_REPO" \
  --repo-type dataset \
  --path-in-repo one_video_demo/base \
  --recursive

# 3) Run Transfer mock5 generation on that uploaded base video.
run_step "Transfer mock5 generation" "$TRANSFER_TIMEOUT_SEC" \
scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video_ssh.sh \
  "https://huggingface.co/datasets/$HF_DATASET_REPO/resolve/main/one_video_demo/base/laundry_seed_humanoid_batch7_01.mp4"

# 4) Run Reason2 for one video (streaming output).
run_step "Reason2 single-video curation" "$REASON_TIMEOUT_SEC" \
python scripts/examples/laundry-mvp/runs/run_single_hf_video_reason.py \
  --repo-id r0bOt13/laundry-seed-videos \
  --video-path humanoids_batch7_text2video/laundry_seed_humanoid_batch7_01.mp4 \
  --work-dir scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video \
  --endpoint "http://$VLLM_ENDPOINT/v1/chat/completions" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B \
  --stream

# 5) Print raw and curated Reason outputs.
run_step "Print Reason raw output" 60 \
jq . "scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video/reason2_output.json"
run_step "Print Reason curated output" 60 \
jq . "scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video/curated.jsonl"

# 6) Convert Reason output to policy tasks.
run_step "Convert Reason to policy tasks" "$POLICY_TIMEOUT_SEC" \
python scripts/examples/laundry-mvp/policy/reason_to_policy_real_robot.py \
  --input-jsonl scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video/curated.jsonl \
  --output-jsonl scripts/examples/laundry-mvp/outputs/policy_conversion/batch7_one_video_policy_tasks.jsonl \
  --min-quality 2

# 7) Build train/val/test manifests.
run_step "Build manifests" "$POLICY_TIMEOUT_SEC" \
python scripts/examples/laundry-mvp/pipeline/build_training_manifest.py \
  --input-jsonl scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video/curated.jsonl \
  --output-dir scripts/examples/laundry-mvp/outputs/manifests/batch7_one_video \
  --min-quality 2

# 8) Export policy dataset bridge artifact.
run_step "Export policy dataset" "$POLICY_TIMEOUT_SEC" \
python scripts/examples/laundry-mvp/policy/export_cosmos_policy_dataset.py \
  --manifest-dir scripts/examples/laundry-mvp/outputs/manifests/batch7_one_video \
  --policy-tasks-jsonl scripts/examples/laundry-mvp/outputs/policy_conversion/batch7_one_video_policy_tasks.jsonl \
  --output-dir scripts/examples/laundry-mvp/outputs/policy_dataset/batch7_one_video

echo "Quick demo complete."
