# Nebius H100: Cosmos Predict2.5 Minimal Seed Generation

Scope: generate only the two laundry seed videos, then return URLs to this repo pipeline.

## 1) Set up Predict2.5 environment on Nebius

Use official docs as source of truth:
- Installation: https://docs.nvidia.com/cosmos/latest/predict2.5/installation.html
- Quickstart: https://docs.nvidia.com/cosmos/2.1.0/predict2.5/quickstart_guide.html

Typical flow on GPU instance:

```bash
git clone https://github.com/NVIDIA/Cosmos.git
cd Cosmos

# Follow the official install exactly for dependencies/environment.
# Then verify quickstart once before custom prompts.
```

## 2) Run 2 text2world generations from this project prompts

Copy the input JSON files from this repo to your Nebius machine:
- `scripts/examples/laundry-mvp/data/predict25_inputs/laundry_seed_01_text2world.json`
- `scripts/examples/laundry-mvp/data/predict25_inputs/laundry_seed_02_text2world.json`

Run generation (command shape follows Predict2.5 quickstart):

```bash
python examples/inference.py \
  -i /path/to/laundry_seed_01_text2world.json \
  -o /home/robot/Projects/cosmos/cookbook/cosmos-cookbook/scripts/examples/laundry-mvp/outputs/predict_runs/laundry_seed_01

python examples/inference.py \
  -i /path/to/laundry_seed_02_text2world.json \
  -o /home/robot/Projects/cosmos/cookbook/cosmos-cookbook/scripts/examples/laundry-mvp/outputs/predict_runs/laundry_seed_02
```

## 3) Host both MP4 outputs at URL-accessible paths

Required result:
- `laundry_seed_01.mp4` URL
- `laundry_seed_02.mp4` URL

## 4) Fill manifest + run live curation back in this repo

```bash
python scripts/examples/laundry-mvp/utils/update_seed_manifest_urls.py \
  --url-1 "https://YOUR_HOST/path/laundry_seed_01.mp4" \
  --url-2 "https://YOUR_HOST/path/laundry_seed_02.mp4"

export VLLM_ENDPOINT="YOUR_HOST:8000"
export VLLM_API_KEY="YOUR_KEY"
./scripts/examples/laundry-mvp/runs/run_seed2_live.sh
```

## 5) Acceptance gate check

Inspect `scripts/examples/laundry-mvp/outputs/pipeline_seed2_live/curated.jsonl`:
1. Each `reason2_score.quality_score >= 4`
2. `laundry_seed_01`: `step_segments.pick_clothes.success == true`
3. `laundry_seed_02`: `step_segments.load_washer.success == true` and `step_segments.start_washer.success == true`
