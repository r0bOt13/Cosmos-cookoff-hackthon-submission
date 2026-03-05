#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import hashlib
import json
import math
import random
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic state/action trajectories and fill mapping JSON for laundry MVP"
    )
    parser.add_argument("--mapping-json", type=Path, required=True, help="Input mapping JSON template")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for synthetic .npz files")
    parser.add_argument(
        "--output-mapping-json",
        type=Path,
        required=True,
        help="Output mapping JSON path with filled state/action paths",
    )
    parser.add_argument("--timesteps", type=int, default=96, help="Trajectory length per episode")
    parser.add_argument("--state-dim", type=int, default=14, help="State feature dimension")
    parser.add_argument("--action-dim", type=int, default=14, help="Action feature dimension")
    parser.add_argument("--seed", type=int, default=20260305, help="Global seed")
    return parser.parse_args()


def episode_rng(seed: int, episode_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{episode_id}".encode("utf-8")).digest()
    ep_seed = int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)
    return random.Random(ep_seed)


def smooth_actions(rng: random.Random, timesteps: int, action_dim: int) -> List[List[float]]:
    # Piecewise phases approximating pick -> load -> start progression.
    actions: List[List[float]] = [[0.0 for _ in range(action_dim)] for _ in range(timesteps)]
    w1 = [rng.uniform(0.25, 0.60) for _ in range(action_dim)]
    w2 = [rng.uniform(0.25, 0.70) for _ in range(action_dim)]
    w3 = [rng.uniform(0.10, 0.35) for _ in range(action_dim)]
    phase = [rng.uniform(0.0, math.pi) for _ in range(action_dim)]
    for i in range(timesteps):
        t = 0.0 if timesteps <= 1 else float(i) / float(timesteps - 1)
        phase_pick = clamp((t - 0.05) / 0.25) - clamp((t - 0.35) / 0.25)
        phase_load = clamp((t - 0.35) / 0.30) - clamp((t - 0.70) / 0.20)
        phase_start = clamp((t - 0.75) / 0.20)
        for d in range(action_dim):
            sinusoid = 0.08 * math.sin(2.0 * math.pi * float(d + 1) * t + phase[d])
            noise = rng.gauss(0.0, 0.015)
            val = w1[d] * phase_pick + w2[d] * phase_load + w3[d] * phase_start + sinusoid + noise
            actions[i][d] = clip(val, -1.0, 1.0)
    return actions


def states_from_actions(rng: random.Random, actions: List[List[float]], state_dim: int) -> List[List[float]]:
    timesteps = len(actions)
    act_dim = len(actions[0]) if actions else 0
    dim = min(act_dim, state_dim)
    gains = [0.7 + (1.3 - 0.7) * (float(i) / float(max(1, dim - 1))) for i in range(dim)]
    state = [[0.0 for _ in range(state_dim)] for _ in range(timesteps)]

    for t in range(timesteps):
        for d in range(dim):
            prev = state[t - 1][d] if t > 0 else 0.0
            vel = actions[t][d] * gains[d]
            state[t][d] = prev + 0.05 * vel + rng.gauss(0.0, 0.01)
    return state


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def clamp(x: float) -> float:
    return clip(x, 0.0, 1.0)


def npy_bytes_float32_2d(arr: List[List[float]]) -> bytes:
    rows = len(arr)
    cols = len(arr[0]) if rows > 0 else 0
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    header_bytes = header.encode("latin1")

    magic = b"\x93NUMPY"
    version = b"\x01\x00"
    preamble = len(magic) + len(version) + 2
    pad_len = (16 - ((preamble + len(header_bytes) + 1) % 16)) % 16
    final_header = header_bytes + (b" " * pad_len) + b"\n"
    hlen = struct.pack("<H", len(final_header))

    data = bytearray()
    for row in arr:
        for x in row:
            data.extend(struct.pack("<f", float(x)))

    return magic + version + hlen + final_header + bytes(data)


def write_npz(path: Path, arrays: Dict[str, List[List[float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, arr in arrays.items():
            zf.writestr(f"{name}.npy", npy_bytes_float32_2d(arr))


def build_episode_npz(
    out_dir: Path,
    episode_id: str,
    timesteps: int,
    state_dim: int,
    action_dim: int,
    seed: int,
) -> Tuple[Path, Path]:
    rng = episode_rng(seed=seed, episode_id=episode_id)
    actions = smooth_actions(rng=rng, timesteps=timesteps, action_dim=action_dim)
    states = states_from_actions(rng=rng, actions=actions, state_dim=state_dim)

    state_path = out_dir / f"{episode_id}_state.npz"
    action_path = out_dir / f"{episode_id}_action.npz"

    write_npz(state_path, {"states": states, "state": states, "qpos": states, "proprio": states})
    write_npz(action_path, {"actions": actions, "action": actions})
    return state_path, action_path


def main() -> None:
    args = parse_args()
    mapping = json.loads(args.mapping_json.read_text(encoding="utf-8"))
    episodes: Dict[str, Dict[str, str]] = mapping.get("episodes", {})
    if not episodes:
        raise ValueError(f"No episodes found in mapping JSON: {args.mapping_json}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for episode_id, row in episodes.items():
        state_path, action_path = build_episode_npz(
            out_dir=args.output_dir,
            episode_id=episode_id,
            timesteps=args.timesteps,
            state_dim=args.state_dim,
            action_dim=args.action_dim,
            seed=args.seed,
        )
        row["state_path"] = str(state_path.resolve())
        row["action_path"] = str(action_path.resolve())
        written += 1

    notes = mapping.get("notes", [])
    notes.append(
        "Synthetic trajectories generated by generate_synthetic_trajectories.py for pipeline validation only."
    )
    mapping["notes"] = notes

    args.output_mapping_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_mapping_json.write_text(json.dumps(mapping, indent=2, ensure_ascii=True), encoding="utf-8")

    summary = {
        "episodes": len(episodes),
        "written_npz_pairs": written,
        "output_dir": str(args.output_dir),
        "output_mapping_json": str(args.output_mapping_json),
        "timesteps": args.timesteps,
        "state_dim": args.state_dim,
        "action_dim": args.action_dim,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
