#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_CONFIG = Path("scripts/examples/laundry-mvp/configs/humanoid_batch4_scene.json")
DEFAULT_OUTPUT_DIR = Path("scripts/examples/laundry-mvp/data/predict25_inputs_humanoid_batch4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic humanoid Predict2.5 inputs from scene config")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Scene config JSON path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for JSON inputs")
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overwrite existing files in output directory",
    )
    return parser.parse_args()


def build_prompt(core: Dict[str, str], variant_details: str) -> str:
    parts: List[str] = [
        core["scene"].strip(),
        core["camera"].strip(),
        core["embodiment"].strip(),
        f"Variant details: {variant_details.strip()}",
        core["task"].strip(),
        core["negatives"].strip(),
        core["physics"].strip(),
    ]
    return " ".join(parts)


def load_config(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_top = ["output_prefix", "inference_type", "count", "immutable_core", "mutable_variants"]
    for key in required_top:
        if key not in payload:
            raise ValueError(f"Missing required config key: {key}")
    core = payload["immutable_core"]
    for key in ["scene", "camera", "embodiment", "task", "negatives", "physics"]:
        if key not in core or not str(core[key]).strip():
            raise ValueError(f"Missing immutable_core.{key}")
    variants = payload["mutable_variants"]
    if not isinstance(variants, list) or not variants:
        raise ValueError("mutable_variants must be a non-empty list")
    return payload


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())

    output_prefix = str(config["output_prefix"])
    inference_type = str(config["inference_type"])
    target_count = int(config["count"])
    core = config["immutable_core"]
    variants: List[Dict[str, Any]] = config["mutable_variants"]

    if target_count > len(variants):
        raise ValueError("count cannot be greater than number of mutable_variants")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    built: List[str] = []

    for idx in range(target_count):
        variant = variants[idx]
        details = str(variant.get("details", "")).strip()
        if not details:
            raise ValueError(f"Variant {idx + 1} missing non-empty details")

        name = f"{output_prefix}_{idx + 1:02d}"
        payload = {
            "inference_type": inference_type,
            "name": name,
            "prompt": build_prompt(core, details),
        }

        out_path = args.output_dir / f"{name}_text2world.json"
        if out_path.exists() and not args.overwrite:
            continue
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        built.append(str(out_path))

    print(json.dumps({"count": len(built), "output_dir": str(args.output_dir), "files": built}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
