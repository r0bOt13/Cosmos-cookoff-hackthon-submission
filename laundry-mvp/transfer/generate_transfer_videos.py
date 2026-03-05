#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cosmos Transfer2.5 JSON inputs and save local MP4s")
    parser.add_argument("--mode", choices=["local", "ssh"], default="local", help="Transfer execution mode")
    parser.add_argument("--transfer-root", type=Path, default=None, help="Path to local cosmos-transfer2.5 repo")
    parser.add_argument(
        "--input-json",
        type=Path,
        nargs="*",
        default=[],
        help="Transfer input JSON file(s). Can be combined with --input-dir.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing Transfer input JSON files. Picks *.json.",
    )
    parser.add_argument(
        "--run-output-root",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/outputs/transfer_runs"),
        help="Intermediate output root (local mode) or local staging root (ssh mode)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/generated_videos/transfer_generated"),
        help="Final local MP4 destination directory",
    )
    parser.add_argument("--python-bin", default="python", help="Python executable for local mode")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("TRANSFER_ENDPOINT", ""),
        help="Alias for --ssh-host (for env-driven usage)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("TRANSFER_API_KEY", ""),
        help="Alias for --ssh-key (expects SSH private key path)",
    )
    parser.add_argument("--ssh-host", default=os.getenv("NEBIUS_HOST", ""), help="Nebius SSH host/IP")
    parser.add_argument("--ssh-user", default=os.getenv("NEBIUS_USER", "ubuntu"), help="Nebius SSH username")
    parser.add_argument("--ssh-port", type=int, default=int(os.getenv("NEBIUS_SSH_PORT", "22")))
    parser.add_argument("--ssh-key", default=os.getenv("SSH_KEY_PATH", ""), help="Path to SSH private key")
    parser.add_argument(
        "--remote-transfer-root",
        default=os.getenv("NEBIUS_TRANSFER_ROOT", ""),
        help="Remote cosmos-transfer2.5 root path (required in ssh mode)",
    )
    parser.add_argument(
        "--remote-python-bin",
        default=os.getenv("NEBIUS_TRANSFER_PYTHON_BIN", "python"),
        help="Remote python executable in ssh mode",
    )
    parser.add_argument(
        "--remote-venv-activate",
        default=os.getenv("NEBIUS_TRANSFER_VENV_ACTIVATE", ""),
        help="Optional remote venv activation path",
    )
    parser.add_argument(
        "--remote-work-root",
        default=os.getenv("NEBIUS_TRANSFER_WORK_ROOT", "/tmp/cosmos_transfer_runs"),
        help="Remote staging/output root in ssh mode",
    )
    parser.add_argument(
        "--stream-remote-logs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream remote command logs in real time (ssh mode)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate even if output MP4 already exists")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    return parser.parse_args()


def collect_input_jsons(args: argparse.Namespace) -> List[Path]:
    paths = set(Path(p).resolve() for p in args.input_json)
    if args.input_dir is not None:
        for path in sorted(args.input_dir.glob("*.json")):
            paths.add(path.resolve())
    ordered = sorted(paths)
    if not ordered:
        raise ValueError("No input JSON files found. Pass --input-json and/or --input-dir.")
    return ordered


def pick_generated_mp4(output_dir: Path) -> Path:
    candidates = sorted(output_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No MP4 produced under {output_dir}")
    return candidates[0]


def run_local(cmd: List[str], dry_run: bool) -> None:
    print("+", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def ssh_base(args: argparse.Namespace) -> List[str]:
    cmd = ["ssh", "-p", str(args.ssh_port)]
    if args.ssh_key:
        cmd.extend(["-i", args.ssh_key])
    cmd.append(f"{args.ssh_user}@{args.ssh_host}")
    return cmd


def scp_base(args: argparse.Namespace) -> List[str]:
    cmd = ["scp", "-P", str(args.ssh_port)]
    if args.ssh_key:
        cmd.extend(["-i", args.ssh_key])
    return cmd


def run_cmd(cmd: List[str], dry_run: bool, stream: bool = False) -> None:
    print("+", " ".join(cmd))
    if not dry_run:
        if stream:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            out: List[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                out.append(line)
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(
                    "Command failed.\n"
                    f"Command: {' '.join(cmd)}\n"
                    f"Exit code: {rc}\n"
                    f"Output:\n{''.join(out)}"
                )
            return
        subprocess.run(cmd, check=True)


def is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned[:200] if len(cleaned) > 200 else cleaned


def candidate_path_keys() -> List[str]:
    return ["video_path", "prompt_path", "image_context_path", "control_path", "mask_path"]


def rewrite_payload_paths_for_ssh(
    args: argparse.Namespace,
    payload: Dict[str, object],
    name: str,
    dry_run: bool,
    uploaded_local_files: Dict[str, str],
    downloaded_urls: Dict[str, str],
) -> Dict[str, object]:
    remote_assets_dir = f"{args.remote_work_root.rstrip('/')}/assets"
    run_cmd([*ssh_base(args), f"set -euo pipefail; mkdir -p {shlex.quote(remote_assets_dir)}"], dry_run)

    def maybe_rewrite_value(value: object, key: str) -> object:
        if not isinstance(value, str) or key not in candidate_path_keys():
            return value
        if is_url(value):
            if value in downloaded_urls:
                return downloaded_urls[value]
            url_tail = value.rstrip("/").split("/")[-1] or f"{name}_{key}.bin"
            remote_name = sanitize_filename(f"url_{url_tail}")
            remote_path = f"{remote_assets_dir}/{remote_name}"
            remote_cmd = (
                "set -euo pipefail; "
                f"if [ ! -f {shlex.quote(remote_path)} ]; then "
                f"curl -L {shlex.quote(value)} -o {shlex.quote(remote_path)}; "
                "fi"
            )
            run_cmd([*ssh_base(args), remote_cmd], dry_run)
            downloaded_urls[value] = remote_path
            return remote_path

        local_path = Path(value).expanduser()
        if local_path.exists():
            local_abs = str(local_path.resolve())
            if local_abs in uploaded_local_files:
                return uploaded_local_files[local_abs]
            remote_name = sanitize_filename(f"{local_path.stem}_{local_path.name}")
            remote_path = f"{remote_assets_dir}/{remote_name}"
            run_cmd([*scp_base(args), local_abs, f"{args.ssh_user}@{args.ssh_host}:{remote_path}"], dry_run)
            uploaded_local_files[local_abs] = remote_path
            return remote_path

        return value

    def walk(node: object) -> object:
        if isinstance(node, dict):
            return {k: walk(maybe_rewrite_value(v, k)) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(payload)  # type: ignore[return-value]


def run_transfer_ssh(
    args: argparse.Namespace,
    input_json: Path,
    payload: Dict[str, object],
    name: str,
    final_video: Path,
    uploaded_local_files: Dict[str, str],
    downloaded_urls: Dict[str, str],
) -> Dict[str, str]:
    remote_inputs_dir = f"{args.remote_work_root.rstrip('/')}/inputs"
    remote_out_dir = f"{args.remote_work_root.rstrip('/')}/outputs/{name}"
    remote_final_dir = f"{args.remote_work_root.rstrip('/')}/final"
    remote_input_json = f"{remote_inputs_dir}/{name}.json"
    remote_final_mp4 = f"{remote_final_dir}/{name}.mp4"

    prep_cmd = (
        "set -euo pipefail; "
        f"mkdir -p {shlex.quote(remote_inputs_dir)} {shlex.quote(remote_out_dir)} {shlex.quote(remote_final_dir)}; "
        f"rm -f {shlex.quote(remote_final_mp4)}"
    )
    run_cmd([*ssh_base(args), prep_cmd], args.dry_run)

    rewritten = rewrite_payload_paths_for_ssh(
        args=args,
        payload=payload,
        name=name,
        dry_run=args.dry_run,
        uploaded_local_files=uploaded_local_files,
        downloaded_urls=downloaded_urls,
    )
    staged_json = args.run_output_root / f"{name}.remote.json"
    staged_json.parent.mkdir(parents=True, exist_ok=True)
    staged_json.write_text(json.dumps(rewritten, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    run_cmd([*scp_base(args), str(staged_json), f"{args.ssh_user}@{args.ssh_host}:{remote_input_json}"], args.dry_run)

    activate = f"source {args.remote_venv_activate}; " if args.remote_venv_activate else ""
    remote_run = (
        "set -euo pipefail; "
        f"{activate}"
        f"cd {shlex.quote(args.remote_transfer_root)}; "
        f"{shlex.quote(args.remote_python_bin)} examples/inference.py "
        f"--input-files {shlex.quote(remote_input_json)} "
        f"--output-dir {shlex.quote(remote_out_dir)}; "
        f"mp4=$(find {shlex.quote(remote_out_dir)} -type f -name '*.mp4' | head -n 1); "
        "if [ -z \"$mp4\" ]; then echo 'No MP4 generated' >&2; exit 1; fi; "
        f"cp \"$mp4\" {shlex.quote(remote_final_mp4)}"
    )
    run_cmd([*ssh_base(args), remote_run], args.dry_run, stream=args.stream_remote_logs)
    run_cmd([*scp_base(args), f"{args.ssh_user}@{args.ssh_host}:{remote_final_mp4}", str(final_video)], args.dry_run)

    return {
        "input_json": str(input_json),
        "remote_input_json": remote_input_json,
        "remote_output_dir": remote_out_dir,
        "remote_final_mp4": remote_final_mp4,
        "final_video": str(final_video),
        "status": "dry_run" if args.dry_run else "ok",
    }


def main() -> None:
    args = parse_args()
    if args.endpoint and not args.ssh_host:
        args.ssh_host = args.endpoint
    if args.api_key and not args.ssh_key:
        args.ssh_key = args.api_key

    inputs = collect_input_jsons(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.run_output_root.mkdir(parents=True, exist_ok=True)

    transfer_root: Optional[Path] = None
    if args.mode == "local":
        if args.transfer_root is None:
            raise ValueError("--transfer-root is required in local mode")
        transfer_root = args.transfer_root.resolve()
        if not (transfer_root / "examples" / "inference.py").exists():
            raise FileNotFoundError(f"Transfer inference entrypoint not found under {transfer_root}")
    else:
        if not args.ssh_host:
            raise ValueError("ssh mode requires --ssh-host (or --endpoint / TRANSFER_ENDPOINT)")
        if not args.remote_transfer_root:
            raise ValueError("ssh mode requires --remote-transfer-root (or NEBIUS_TRANSFER_ROOT)")

    results: List[Dict[str, str]] = []
    uploaded_local_files: Dict[str, str] = {}
    downloaded_urls: Dict[str, str] = {}
    for input_json in inputs:
        payload = json.loads(input_json.read_text(encoding="utf-8"))
        name = str(payload.get("name") or input_json.stem)
        run_output_dir = args.run_output_root / name
        final_video = args.output_dir / f"{name}.mp4"

        if final_video.exists() and not args.overwrite:
            print(f"Skipping existing local video: {final_video}")
            results.append({"input_json": str(input_json), "final_video": str(final_video), "status": "skipped"})
            continue

        if args.mode == "local":
            local_payload = copy.deepcopy(payload)
            staged_local_json = args.run_output_root / f"{name}.local.json"
            staged_local_json.parent.mkdir(parents=True, exist_ok=True)
            staged_local_json.write_text(
                json.dumps(local_payload, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
            cmd = [
                args.python_bin,
                str((transfer_root / "examples" / "inference.py").resolve()),
                "--input-files",
                str(staged_local_json),
                "--output-dir",
                str(run_output_dir),
            ]
            run_local(cmd, args.dry_run)
            if args.dry_run:
                results.append({"input_json": str(input_json), "final_video": str(final_video), "status": "dry_run"})
                continue
            generated_mp4 = pick_generated_mp4(run_output_dir)
            shutil.copy2(generated_mp4, final_video)
            print(f"Saved local video: {final_video}")
            results.append(
                {
                    "input_json": str(input_json),
                    "generated_mp4": str(generated_mp4),
                    "final_video": str(final_video),
                    "status": "ok",
                }
            )
        else:
            remote_result = run_transfer_ssh(
                args=args,
                input_json=input_json,
                payload=payload,
                name=name,
                final_video=final_video,
                uploaded_local_files=uploaded_local_files,
                downloaded_urls=downloaded_urls,
            )
            if not args.dry_run:
                print(f"Saved local video: {final_video}")
            results.append(remote_result)

    print(json.dumps({"count": len(results), "results": results}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
