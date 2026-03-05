# Laundry Seed Video Generation Workflow (Humanoid-First, Predict -> HF -> Reason -> Trajectory Dataset)

## Objective
Run a low-friction loop:
1. Generate local seed videos from Predict JSON inputs.
2. Upload generated videos to Hugging Face dataset repo (skip duplicates).
3. Send one HF video at a time to Reason2 and save raw Reason output.
4. Convert Reason outputs into policy-facing real robot task records.
5. Export split manifests into a policy-training bridge dataset and check trajectory readiness.
6. Build a policy-agnostic trajectory dataset package (`video/state/action/meta`) for downstream policy training.

## Why this is cost-efficient
1. Small batch sizes first.
2. Single fixed camera and short durations (8-10s).
3. Curation immediately after generation to avoid waste.
4. Humanoid-only embodiment in early batches; generalization later.

## Inputs
- Prompts file: `scripts/examples/laundry-mvp/data/cosmos_seed_video_prompts.json`
- Ready Predict2.5 input JSON sets (humanoid-first):
  - `scripts/examples/laundry-mvp/data/predict25_inputs/laundry_seed_01_text2world.json`
  - `scripts/examples/laundry-mvp/data/predict25_inputs/laundry_seed_02_text2world.json`
  - `scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch6/laundry_seed_08..13_text2world.json`

## Session env bootstrap (recommended)
1. Create one local env file once:

```bash
cp scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.example.sh \
  scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh
```

2. Edit `scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh` with real values.
3. Source once per new shell:

```bash
source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh
laundry_mvp_env_check
```

## Step-by-step
0. Regenerate deterministic batch4 humanoid inputs from the canonical scene config:

```bash
python scripts/examples/laundry-mvp/predict/build_humanoid_batch_from_scene.py \
  --config scripts/examples/laundry-mvp/configs/humanoid_batch4_scene.json \
  --output-dir scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch4 \
  --overwrite
```

1. Generate local videos from Predict JSONs:

```bash
python scripts/examples/laundry-mvp/predict/generate_predict_videos.py \
  --predict-root /path/to/cosmos-predict2.5 \
  --input-dir scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch6 \
  --output-dir scripts/examples/laundry-mvp/generated_videos
```

2. Upload generated videos from a folder to HF dataset repo and skip already uploaded files:

```bash
python scripts/examples/laundry-mvp/hosting/upload_videos_to_hf_dataset.py \
  --local-dir scripts/examples/laundry-mvp/generated_videos \
  --repo-id r0bOt13/laundry-seed-videos \
  --repo-type dataset \
  --recursive
```

3. Run single HF video through Reason2 (URL creation + curation in one command):

```bash
export VLLM_ENDPOINT="YOUR_HOST:8000"
export VLLM_API_KEY="YOUR_KEY"
python scripts/examples/laundry-mvp/runs/run_single_hf_video_reason.py \
  --repo-id r0bOt13/laundry-seed-videos \
  --video-path laundry_seed_01.mp4 \
  --work-dir scripts/examples/laundry-mvp/outputs/reason_single/seed01 \
  --endpoint "http://$VLLM_ENDPOINT/v1/chat/completions" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B
```

4. Transfer mock test (one accepted clip -> 5 environment variants, motion preserved):

VM setup (from official Transfer2.5 setup/inference flow):

```bash
# On your VM
cd ~
git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5
git lfs install
git lfs pull

# Follow repo setup docs, then verify:
python examples/inference.py -i assets/base/multi_control.json -o outputs/base
```

Run laundry mock5 from one accepted source video:

```bash
scripts/examples/laundry-mvp/runs/run_transfer_mock5_one_video.sh \
  scripts/examples/laundry-mvp/generated_videos/humanoids_batch7_text2video/laundry_seed_humanoid_batch7_01.mp4 \
  /home/ubuntu/cosmos-transfer2.5
```

This generates:
- 5 Transfer input JSONs in `scripts/examples/laundry-mvp/data/transfer25_inputs/mock5_<video_stem>/`
- 5 output videos in `scripts/examples/laundry-mvp/generated_videos/transfer_mock5_<video_stem>/`

JSON style mirrors robotics gallery patterns:
- `video_path` fixed to source clip (motion anchor)
- `guidance` + `edge.control_weight` + `vis.control_weight`
- environment-focused prompt changes only

5. Convert Reason outputs into policy-facing real robot task records:

```bash
python scripts/examples/laundry-mvp/policy/reason_to_policy_real_robot.py \
  --input-jsonl scripts/examples/laundry-mvp/outputs/reason_single/seed01/curated.jsonl \
  --output-jsonl scripts/examples/laundry-mvp/outputs/policy_conversion/seed01_policy_tasks.jsonl
```

6. Build split manifests from curated batch and export policy-training bridge dataset:

```bash
python scripts/examples/laundry-mvp/pipeline/build_training_manifest.py \
  --input-jsonl scripts/examples/laundry-mvp/outputs/reason_batch/batch01/curated.jsonl \
  --output-dir scripts/examples/laundry-mvp/outputs/manifests/batch01 \
  --min-quality 4

python scripts/examples/laundry-mvp/policy/export_cosmos_policy_dataset.py \
  --manifest-dir scripts/examples/laundry-mvp/outputs/manifests/batch01 \
  --policy-tasks-jsonl scripts/examples/laundry-mvp/outputs/policy_conversion/batch01_policy_tasks.jsonl \
  --output-dir scripts/examples/laundry-mvp/outputs/policy_dataset/batch01
```

7. Build policy-agnostic trajectory dataset package:

```bash
python scripts/examples/laundry-mvp/policy/build_policy_agnostic_trajectory_dataset.py \
  --input-dir scripts/examples/laundry-mvp/outputs/policy_dataset/batch01 \
  --output-dir scripts/examples/laundry-mvp/outputs/trajectory_dataset/batch01 \
  --video-key source_video_uri \
  --link-mode symlink
```

8. Optional: preserve 2-seed batch gate check from earlier flow:

```bash
python scripts/examples/laundry-mvp/curation/check_seed2_acceptance.py \
  --curated-jsonl scripts/examples/laundry-mvp/outputs/pipeline_seed2_live/curated.jsonl
```
