License: Apache-2.0
Author: robot01-kannalakshmanan

README
--------------------
Hello,
For a quick demo check-out the cosmos demo folder, same readme exists in that folder as well, with just the below demo content.
All the other project files are in laundry-mvp
if you are using a AI agent to read this, there is prompt.md file for your AI agent to go through and help you run.

my hf dataset: https://huggingface.co/datasets/r0bOt13/laundry-seed-videos 

Requirements
Ideally for demo, this project requires VM's to be set up, as well as hf account's / hf key to access hugging face repo's
I used 2 VM's
Predict + transfer - H200 128gb memory
Reason2 - H100 40gb memory
update and populate all ENV variables before running. instructions below. 


If you are trying to replicate this setup and have issues, paste the laundry-mvp folder inside your cosmos-cookbook clone, if you face any issues with path(which you shouldn't) 
this folder lived here in my project.
Projects/cosmos/cookbook/cosmos-cookbook/scripts/examples/laundry-mvp

All the generated video's live in generated video's folder.Every folder should be very self explanatory. 


Purpose
-------
Run a minimal end-to-end laundry MVP demo with one seed:
predict -> HF upload -> transfer -> reason -> policy packaging

File to run
-----------
scripts/examples/laundry-mvp/demo_pipeline/quick_demo.sh

Prerequisites
-------------
1) Fill env vars in:
   scripts/examples/laundry-mvp/runs/laundry_mvp_env.local.sh

2) Required env vars:
   - NEBIUS_HOST
   - NEBIUS_USER
   - SSH_KEY_PATH
   - NEBIUS_PREDICT_ROOT
   - NEBIUS_PREDICT_VENV_ACTIVATE
   - NEBIUS_TRANSFER_ROOT
   - NEBIUS_TRANSFER_VENV_ACTIVATE
   - HF_TOKEN
   - HF_DATASET_REPO
   - VLLM_ENDPOINT
   - VLLM_API_KEY

What the quick demo script does
-------------------------------
1) Sources laundry env script.
2) Checks SSH host connectivity (Predict/Transfer VM).
3) Checks Reason endpoint TCP connectivity.
4) Generates one Predict video (SSH mode, streamed logs).
5) Uploads generated video to HF at one_video_demo/base.
6) Runs Transfer mock5 from the uploaded base video URL.
7) Runs Reason2 single-video curation with stream enabled.
8) Prints raw Reason JSON and curated JSONL via jq.
9) Converts curated output to policy tasks.
10) Builds manifests.
11) Exports policy dataset bridge output.

Timeouts and errors
-------------------
The script now fails fast with explicit messages for:
- SSH host not reachable
- Reason endpoint not reachable
- Missing env vars or missing commands
- Per-step timeout

Default timeout env vars (seconds):
- PREDICT_TIMEOUT_SEC=7200
- UPLOAD_TIMEOUT_SEC=1800
- TRANSFER_TIMEOUT_SEC=7200
- REASON_TIMEOUT_SEC=1800
- POLICY_TIMEOUT_SEC=600

Example override before running:
export TRANSFER_TIMEOUT_SEC=10800
export REASON_TIMEOUT_SEC=2400

How to run
----------
cd /home/robot/Projects/cosmos/cookbook/cosmos-cookbook
scripts/examples/laundry-mvp/demo_pipeline/quick_demo.sh

Outputs created
---------------
- Predict video:
  scripts/examples/laundry-mvp/generated_videos/one_video_demo/

- Reason outputs:
  scripts/examples/laundry-mvp/outputs/reason_single/batch7_one_video/

- Policy conversion:
  scripts/examples/laundry-mvp/outputs/policy_conversion/batch7_one_video_policy_tasks.jsonl

- Manifests:
  scripts/examples/laundry-mvp/outputs/manifests/batch7_one_video/

- Policy dataset:
  scripts/examples/laundry-mvp/outputs/policy_dataset/batch7_one_video/

Default local Reason input video
--------------------------------
Copied for convenience:
scripts/examples/laundry-mvp/demo_pipeline/reason_local_input/laundry_seed_humanoid_batch7_01.mp4

Run Reason locally against this file (without HF) by serving it over localhost:

1) Start local file server from repo root:
python -m http.server 18080

2) In another shell:
source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh
python scripts/examples/laundry-mvp/curation/run_reason2_raw.py \
  --video-url "http://127.0.0.1:18080/scripts/examples/laundry-mvp/demo_pipeline/reason_local_input/laundry_seed_humanoid_batch7_01.mp4" \
  --output-json scripts/examples/laundry-mvp/outputs/reason_single/local_reason_default/reason2_output.json \
  --endpoint "http://$VLLM_ENDPOINT/v1/chat/completions" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B \
  --stream
