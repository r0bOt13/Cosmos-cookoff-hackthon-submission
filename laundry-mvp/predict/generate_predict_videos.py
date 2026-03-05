#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cosmos Predict2.5 JSON inputs and save local MP4s")
    parser.add_argument("--mode", choices=["local", "ssh"], default="local", help="Predict execution mode")
    parser.add_argument("--predict-root", type=Path, default=None, help="Path to local cosmos-predict2.5 repo")
    parser.add_argument(
        "--input-json",
        type=Path,
        nargs="*",
        default=[],
        help="Predict input JSON file(s). Can be combined with --input-dir.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing Predict input JSON files. Picks *.json.",
    )
    parser.add_argument(
        "--predict-output-root",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/outputs/predict_runs"),
        help="Intermediate output root (local mode) or local staging root (ssh mode)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/generated_videos"),
        help="Final local MP4 destination directory",
    )
    parser.add_argument("--python-bin", default="python", help="Python executable for Predict")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("PREDICT_ENDPOINT", ""),
        help="Alias for --ssh-host (for env-driven usage)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("PREDICT_API_KEY", ""),
        help="Alias for --ssh-key (expects SSH private key path)",
    )
    parser.add_argument("--ssh-host", default=os.getenv("NEBIUS_SSH_HOST", ""), help="Nebius SSH host/IP")
    parser.add_argument("--ssh-user", default=os.getenv("NEBIUS_SSH_USER", "ubuntu"), help="Nebius SSH username")
    parser.add_argument("--ssh-port", type=int, default=int(os.getenv("NEBIUS_SSH_PORT", "22")))
    parser.add_argument("--ssh-key", default=os.getenv("NEBIUS_SSH_KEY", ""), help="Path to SSH private key")
    parser.add_argument(
        "--remote-predict-root",
        default=os.getenv("NEBIUS_PREDICT_ROOT", ""),
        help="Remote cosmos-predict2.5 root path (required in ssh mode)",
    )
    parser.add_argument(
        "--remote-python-bin",
        default=os.getenv("NEBIUS_PYTHON_BIN", "python"),
        help="Remote python executable in ssh mode",
    )
    parser.add_argument(
        "--remote-venv-activate",
        default=os.getenv("NEBIUS_VENV_ACTIVATE", ""),
        help="Optional remote venv activation path (e.g. /home/ubuntu/cosmos-predict2.5/.venv/bin/activate)",
    )
    parser.add_argument(
        "--remote-work-root",
        default=os.getenv("NEBIUS_PREDICT_WORK_ROOT", "/tmp/cosmos_predict_runs"),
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


def run_predict(
    python_bin: str,
    predict_root: Path,
    input_json: Path,
    output_dir: Path,
    inference_type: str,
    dry_run: bool,
) -> None:
    cmd = [
        python_bin,
        str((predict_root / "examples" / "inference.py").resolve()),
        "-i",
        str(input_json),
        "-o",
        str(output_dir),
        "--inference-type",
        inference_type,
    ]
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

        try:
            subprocess.run(cmd, check=True, text=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            raise RuntimeError(
                "Command failed.\n"
                f"Command: {' '.join(cmd)}\n"
                f"Exit code: {exc.returncode}\n"
                f"STDOUT:\n{stdout}\n"
                f"STDERR:\n{stderr}"
            ) from exc


def run_predict_ssh(
    args: argparse.Namespace,
    input_json: Path,
    name: str,
    inference_type: str,
    final_video: Path,
) -> Dict[str, str]:
    remote_in_dir = f"{args.remote_work_root.rstrip('/')}/inputs"
    remote_out_dir = f"{args.remote_work_root.rstrip('/')}/outputs/{name}"
    remote_final_dir = f"{args.remote_work_root.rstrip('/')}/final"
    remote_input_json = f"{remote_in_dir}/{name}.json"
    remote_final_mp4 = f"{remote_final_dir}/{name}.mp4"

    prep_cmd = [
        *ssh_base(args),
        (
            "set -euo pipefail; "
            f"mkdir -p {remote_in_dir} {remote_out_dir} {remote_final_dir}; "
            f"rm -f {remote_final_mp4}"
        ),
    ]
    run_cmd(prep_cmd, args.dry_run)

    upload_cmd = [*scp_base(args), str(input_json), f"{args.ssh_user}@{args.ssh_host}:{remote_input_json}"]
    run_cmd(upload_cmd, args.dry_run)

    activate = f"source {args.remote_venv_activate}; " if args.remote_venv_activate else ""
    infer_script = "examples/inference.py"
    remote_run = (
        "set -euo pipefail; "
        f"{activate}"
        f"cd {args.remote_predict_root}; "
        f"{args.remote_python_bin} {infer_script} "
        f"-i {remote_input_json} -o {remote_out_dir} --inference-type={inference_type}; "
        f"mp4=$(find {remote_out_dir} -type f -name '*.mp4' | head -n 1); "
        "if [ -z \"$mp4\" ]; then echo 'No MP4 generated' >&2; exit 1; fi; "
        f"cp \"$mp4\" {remote_final_mp4}"
    )
    run_cmd([*ssh_base(args), remote_run], args.dry_run, stream=args.stream_remote_logs)

    download_cmd = [*scp_base(args), f"{args.ssh_user}@{args.ssh_host}:{remote_final_mp4}", str(final_video)]
    run_cmd(download_cmd, args.dry_run)

    status = "dry_run" if args.dry_run else "ok"
    return {
        "input_json": str(input_json),
        "remote_input_json": remote_input_json,
        "remote_output_dir": remote_out_dir,
        "remote_final_mp4": remote_final_mp4,
        "final_video": str(final_video),
        "status": status,
    }


def main() -> None:
    args = parse_args()
    if args.endpoint and not args.ssh_host:
        args.ssh_host = args.endpoint
    if args.api_key and not args.ssh_key:
        args.ssh_key = args.api_key

    inputs = collect_input_jsons(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.predict_output_root.mkdir(parents=True, exist_ok=True)

    predict_root = None
    if args.mode == "local":
        if args.predict_root is None:
            raise ValueError("--predict-root is required in local mode")
        predict_root = args.predict_root.resolve()
        if not (predict_root / "examples" / "inference.py").exists():
            raise FileNotFoundError(f"Predict inference entrypoint not found under {predict_root}")
    else:
        if not args.ssh_host:
            raise ValueError("ssh mode requires --ssh-host (or --endpoint / PREDICT_ENDPOINT)")
        if not args.remote_predict_root:
            raise ValueError("ssh mode requires --remote-predict-root (or NEBIUS_PREDICT_ROOT)")

    results: List[Dict[str, str]] = []
    for input_json in inputs:
        payload = json.loads(input_json.read_text(encoding="utf-8"))
        name = str(payload.get("name") or input_json.stem)
        inference_type = str(payload.get("inference_type") or "text2world")
        run_output_dir = args.predict_output_root / name
        final_video = args.output_dir / f"{name}.mp4"

        if final_video.exists() and not args.overwrite:
            print(f"Skipping existing local video: {final_video}")
            results.append(
                {
                    "input_json": str(input_json),
                    "final_video": str(final_video),
                    "status": "skipped_existing",
                }
            )
            continue

        if args.mode == "local":
            run_predict(
                python_bin=args.python_bin,
                predict_root=predict_root,
                input_json=input_json,
                output_dir=run_output_dir,
                inference_type=inference_type,
                dry_run=args.dry_run,
            )

            if args.dry_run:
                results.append(
                    {
                        "input_json": str(input_json),
                        "final_video": str(final_video),
                        "status": "dry_run",
                    }
                )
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
            remote_result = run_predict_ssh(
                args=args,
                input_json=input_json,
                name=name,
                inference_type=inference_type,
                final_video=final_video,
            )
            if not args.dry_run:
                print(f"Saved local video: {final_video}")
            results.append(remote_result)

    print(json.dumps({"count": len(results), "results": results}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
