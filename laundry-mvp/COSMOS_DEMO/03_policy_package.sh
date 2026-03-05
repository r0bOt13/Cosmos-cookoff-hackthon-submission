#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT_DIR"

STATE_FILE="scripts/examples/laundry-mvp/demo_pipeline/.demo_state.env"
if [[ ! -f "$STATE_FILE" ]]; then
  echo "ERROR: missing $STATE_FILE. Run scripts 01 and 02 first."
  exit 1
fi

# shellcheck source=/dev/null
source "$STATE_FILE"

CURATED_JSONL="${TRANSFER_REASON_DIR}/curated.jsonl"
if [[ ! -f "$CURATED_JSONL" ]]; then
  echo "ERROR: missing curated transfer file: $CURATED_JSONL"
  exit 1
fi

POLICY_TASKS="scripts/examples/laundry-mvp/outputs/policy_conversion/${DEMO_ID}_policy_tasks.jsonl"
MANIFEST_DIR="scripts/examples/laundry-mvp/outputs/manifests/${DEMO_ID}"
POLICY_DIR="scripts/examples/laundry-mvp/outputs/policy_dataset/${DEMO_ID}"
MAPPING_TEMPLATE="scripts/examples/laundry-mvp/outputs/policy_dataset/${DEMO_ID}_trajectory_mapping.json"
SYNTH_DIR="scripts/examples/laundry-mvp/outputs/synthetic_trajectories/${DEMO_ID}"
MAPPING_SYNTH="scripts/examples/laundry-mvp/outputs/policy_dataset/${DEMO_ID}_trajectory_mapping.synthetic.json"
POLICY_FILLED_DIR="scripts/examples/laundry-mvp/outputs/policy_dataset/${DEMO_ID}_synthetic_filled"

python scripts/examples/laundry-mvp/policy/reason_to_policy_real_robot.py \
  --input-jsonl "$CURATED_JSONL" \
  --output-jsonl "$POLICY_TASKS" \
  --min-quality 2

python scripts/examples/laundry-mvp/pipeline/build_training_manifest.py \
  --input-jsonl "$CURATED_JSONL" \
  --output-dir "$MANIFEST_DIR" \
  --min-quality 2 \
  --required-steps pick_clothes,load_washer,start_washer

python scripts/examples/laundry-mvp/policy/export_cosmos_policy_dataset.py \
  --manifest-dir "$MANIFEST_DIR" \
  --policy-tasks-jsonl "$POLICY_TASKS" \
  --output-dir "$POLICY_DIR"

if [[ -s "${POLICY_DIR}/missing_trajectories.jsonl" ]]; then
  python scripts/examples/laundry-mvp/policy/build_trajectory_mapping_template.py \
    --input-jsonl "${POLICY_DIR}/missing_trajectories.jsonl" \
    --output-json "$MAPPING_TEMPLATE"

  python scripts/examples/laundry-mvp/policy/generate_synthetic_trajectories.py \
    --mapping-json "$MAPPING_TEMPLATE" \
    --output-dir "$SYNTH_DIR" \
    --output-mapping-json "$MAPPING_SYNTH"

  python scripts/examples/laundry-mvp/policy/apply_trajectory_mapping.py \
    --input-dir "$POLICY_DIR" \
    --mapping-json "$MAPPING_SYNTH" \
    --output-dir "$POLICY_FILLED_DIR"
fi

echo "Policy tasks:"
wc -l "$POLICY_TASKS"
echo ""
echo "Manifest summary:"
cat "${MANIFEST_DIR}/manifest_summary.json"
echo ""
echo "Policy dataset summary:"
cat "${POLICY_DIR}/summary.json"

if [[ -f "${POLICY_FILLED_DIR}/dataset_all.jsonl" ]]; then
  echo ""
  echo "Synthetic motion-filled trajectory readiness:"
  python - "$POLICY_FILLED_DIR/dataset_all.jsonl" <<'PY'
import json,sys
p=sys.argv[1]
rows=[json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
ready=sum(1 for r in rows if r.get("trajectory_ready"))
print(json.dumps({"rows":len(rows),"trajectory_ready":ready}, indent=2))
PY
fi

echo ""
echo "Done."
echo "Policy tasks: $POLICY_TASKS"
echo "Manifest dir: $MANIFEST_DIR"
echo "Policy dataset dir: $POLICY_DIR"
if [[ -d "$SYNTH_DIR" ]]; then
  echo "Synthetic motion dir: $SYNTH_DIR"
fi
