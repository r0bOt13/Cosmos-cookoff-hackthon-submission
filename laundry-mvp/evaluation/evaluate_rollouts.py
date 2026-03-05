# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

REQUIRED_STEPS = ["pick_clothes", "load_washer", "start_washer"]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate laundry rollout success metrics")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Rollout result JSONL")
    parser.add_argument("--output-json", type=Path, required=True, help="Evaluation report JSON")
    return parser.parse_args()


def safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input_jsonl)
    total = len(rows)

    if total == 0:
        report = {
            "num_episodes": 0,
            "end_to_end_success_rate": 0.0,
            "step_success_rates": {step: 0.0 for step in REQUIRED_STEPS},
            "avg_completion_time_sec": 0.0,
            "failure_counts": {},
        }
        write_json(args.output_json, report)
        print(json.dumps(report, indent=2))
        return

    step_success = {step: 0 for step in REQUIRED_STEPS}
    e2e_success = 0
    completion_times: List[float] = []
    failure_counts: Dict[str, int] = {}

    for row in rows:
        steps = row.get("steps", {})
        all_steps_ok = True
        for step in REQUIRED_STEPS:
            ok = bool(steps.get(step, {}).get("success", False))
            if ok:
                step_success[step] += 1
            else:
                all_steps_ok = False

        if all_steps_ok:
            e2e_success += 1
            completion_times.append(float(row.get("completion_time_sec", 0.0)))

        for tag in row.get("failure_tags", []):
            failure_counts[tag] = failure_counts.get(tag, 0) + 1

    report = {
        "num_episodes": total,
        "end_to_end_success_rate": e2e_success / total,
        "step_success_rates": {step: step_success[step] / total for step in REQUIRED_STEPS},
        "avg_completion_time_sec": safe_mean(completion_times),
        "failure_counts": failure_counts,
    }

    write_json(args.output_json, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
