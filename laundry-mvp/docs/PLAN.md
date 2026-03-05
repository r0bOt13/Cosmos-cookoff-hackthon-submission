# Laundry MVP Plan (Simulation-Only)

Last updated (UTC): 2026-03-01 16:58:00Z

## Goal
Build a first working simulation pipeline for a laundry robot task that completes:
1. `pick_clothes`
2. `load_washer`
3. `start_washer`

Primary KPI: **end-to-end success rate**.

## Locked Architecture
1. **Cosmos Transfer 2.5**: augment simulation trajectories with visual/domain variation.
2. **Cosmos Reason 2**: curate and score trajectories, detect step-level failures, segment task stages.
3. **Cosmos Predict2 / Cosmos Policy-style training**: learn control policy from curated trajectories.

## Scope (MVP v1)
1. Simulation only, no real-world testing.
2. Humanoid-first embodiment lock for initial success.
3. Washer door starts open for v1.
4. Single cloth/task variant first.
5. Two camera tracks only: fixed third-person and ego first-person.
6. Direct policy mode first (no best-of-N planning).

## Data/Interface Contracts
1. Episode record schema: `scripts/examples/laundry-mvp/schemas/episode_record.schema.json`
2. Reason2 score schema: `scripts/examples/laundry-mvp/schemas/reason2_score.schema.json`
3. Training manifest schema: `scripts/examples/laundry-mvp/schemas/training_manifest_entry.schema.json`
4. Evaluation report schema: `scripts/examples/laundry-mvp/schemas/evaluation_report.schema.json`

## Implemented Pipeline Components
1. Transfer job generator: `scripts/examples/laundry-mvp/pipeline/build_transfer_jobs.py`
2. Reason2 curation runner: `scripts/examples/laundry-mvp/curation/reason2_curate.py`
3. Manifest builder: `scripts/examples/laundry-mvp/pipeline/build_training_manifest.py`
4. Rollout evaluator: `scripts/examples/laundry-mvp/evaluation/evaluate_rollouts.py`
5. Orchestrator: `scripts/examples/laundry-mvp/pipeline/orchestrate_mvp.py`

## Immediate Next Execution Steps
1. Generate humanoid-only seed videos (`laundry_seed_08..13`) with strict prompt constraints.
2. Run live Reason2 curation with tightened humanoid acceptance rubric.
3. Build filtered train/val/test manifests from curated outputs.
4. Export manifests + policy tasks into policy dataset artifact (`export_cosmos_policy_dataset.py`).
5. Replace placeholder trajectory paths with real simulator/robot trajectory files.
6. Run strict trajectory validation and prepare first VM training handoff.

## Commands Reference
```bash
python scripts/examples/laundry-mvp/pipeline/orchestrate_mvp.py \
  --input-jsonl /path/to/base_episodes.jsonl \
  --work-dir /path/to/workdir \
  --endpoint "http://$VLLM_ENDPOINT/v1/chat/completions" \
  --api-key "$VLLM_API_KEY" \
  --model nvidia/Cosmos-Reason2-8B
```

Dry run mode:

```bash
python scripts/examples/laundry-mvp/pipeline/orchestrate_mvp.py \
  --input-jsonl scripts/examples/laundry-mvp/samples/base_episodes.jsonl \
  --work-dir scripts/examples/laundry-mvp/outputs/pipeline_dryrun \
  --dry-run
```
