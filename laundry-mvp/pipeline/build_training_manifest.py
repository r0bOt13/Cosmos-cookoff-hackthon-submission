# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build train/val/test manifests for laundry MVP")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Curated episodes JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--min-quality", type=int, default=4)
    parser.add_argument(
        "--required-steps",
        default="",
        help=(
            "Comma-separated step names that must succeed "
            "(e.g. pick_clothes,load_washer). Empty means no explicit step gate."
        ),
    )
    parser.add_argument(
        "--ignore-model-keep",
        action="store_true",
        help="If set, do not require reason2_score.keep=true for acceptance.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def step_success(reason2_score: Dict[str, Any], step_name: str) -> bool:
    return bool(reason2_score.get("step_segments", {}).get(step_name, {}).get("success", False))


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input_jsonl)
    required_steps = [s.strip() for s in args.required_steps.split(",") if s.strip()]

    accepted = []
    for row in rows:
        reason = row.get("reason2_score", {})
        quality_ok = int(reason.get("quality_score", 0)) >= args.min_quality
        keep_ok = True if args.ignore_model_keep else bool(reason.get("keep"))
        steps_ok = all(step_success(reason, step) for step in required_steps)
        if quality_ok and keep_ok and steps_ok:
            accepted.append(row)

    for row in accepted:
        row["value_target"] = float(row.get("reason2_score", {}).get("quality_score", 0))

    rnd = random.Random(args.seed)
    rnd.shuffle(accepted)

    n = len(accepted)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)

    train_rows = accepted[:n_train]
    val_rows = accepted[n_train : n_train + n_val]
    test_rows = accepted[n_train + n_val :]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "val.jsonl", val_rows)
    write_jsonl(args.output_dir / "test.jsonl", test_rows)

    summary = {
        "total_input": len(rows),
        "accepted": n,
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
        "min_quality": args.min_quality,
        "required_steps": required_steps,
        "ignore_model_keep": bool(args.ignore_model_keep),
    }
    (args.output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
