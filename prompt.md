# Laundry MVP CLI Prompt

## Project Overview
You are working in a simulation-first laundry robotics MVP built with Cosmos components.

Target task sequence:
1. `pick_clothes`
2. `load_washer`
3. `start_washer`

Pipeline roles:
1. Predict2.5 generates base motion videos.
2. Reason2 curates and scores step success/failures.
3. Transfer2.5 creates environment/style variants while preserving motion.
4. Policy packaging converts curated outputs into policy task + manifest + dataset artifacts.

Current demo intent:
Run one fast end-to-end example for hackathon demonstration.

## Quick Demo Entry Point
Use:
`scripts/examples/laundry-mvp/demo_pipeline/quick_demo.sh`

This script runs:
1. Predict (SSH to VM, streamed logs)
2. Upload base video to HF
3. Transfer mock5 generation (SSH)
4. Reason2 single-video curation (streamed)
5. Print raw + curated Reason outputs
6. Policy conversion + manifest + policy dataset export

## Prerequisites
Fill env values in:
`scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh`

Required variables:
1. `NEBIUS_HOST`
2. `NEBIUS_USER`
3. `SSH_KEY_PATH`
4. `NEBIUS_PREDICT_ROOT`
5. `NEBIUS_PREDICT_VENV_ACTIVATE`
6. `NEBIUS_TRANSFER_ROOT`
7. `NEBIUS_TRANSFER_VENV_ACTIVATE`
8. `HF_TOKEN`
9. `HF_DATASET_REPO`
10. `VLLM_ENDPOINT`
11. `VLLM_API_KEY`

## Run Commands
From repo root:

```bash
cd /home/robot/Projects/cosmos/cookbook/cosmos-cookbook
source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh
scripts/examples/laundry-mvp/demo_pipeline/quick_demo.sh
```

## Optional Timeout Overrides
The quick demo script supports:
1. `PREDICT_TIMEOUT_SEC` (default 7200)
2. `UPLOAD_TIMEOUT_SEC` (default 1800)
3. `TRANSFER_TIMEOUT_SEC` (default 7200)
4. `REASON_TIMEOUT_SEC` (default 1800)
5. `POLICY_TIMEOUT_SEC` (default 600)

Example:

```bash
export TRANSFER_TIMEOUT_SEC=10800
export REASON_TIMEOUT_SEC=2400
scripts/examples/laundry-mvp/demo_pipeline/quick_demo.sh
```

## Key Output Paths
1. Predict output:
`scripts/examples/laundry-mvp/generated_videos/one_video_demo/`
2. Reason output:
`scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video/`
3. Policy tasks:
`scripts/examples/laundry-mvp/outputs/policy_conversion/batch7_one_video_policy_tasks.jsonl`
4. Manifests:
`scripts/examples/laundry-mvp/outputs/manifests/batch7_one_video/`
5. Policy dataset:
`scripts/examples/laundry-mvp/outputs/policy_dataset/batch7_one_video/`

## Local Reason-only Fallback (No HF)
Default local video:
`scripts/examples/laundry-mvp/demo_pipeline/reason_local_input/laundry_seed_humanoid_batch7_01.mp4`

Serve local file:

```bash
python -m http.server 18080
```

Run raw Reason2 in another shell:

```bash
source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh
python scripts/examples/laundry-mvp/curation/run_reason2_raw.py \
  --video-url "http://127.0.0.1:18080/scripts/examples/laundry-mvp/demo_pipeline/reason_local_input/laundry_seed_humanoid_batch7_01.mp4" \
  --output-json scripts/examples/laundry-mvp/outputs/reason_single/local_reason_default/reason2_output.json \
  --endpoint "http://$VLLM_ENDPOINT/v1/chat/completions" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B \
  --stream
```
