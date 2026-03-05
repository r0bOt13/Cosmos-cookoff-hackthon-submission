# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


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
    parser = argparse.ArgumentParser(description="Curate laundry episodes with Cosmos Reason2")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Episode JSONL")
    parser.add_argument("--prompt-file", type=Path, required=True, help="Prompt template")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Curated JSONL")
    parser.add_argument("--model", default="nvidia/Cosmos-Reason2-8B", help="Model name")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("VLLM_ENDPOINT", ""),
        help="OpenAI-compatible /v1/chat/completions endpoint URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY", ""),
        help="Bearer token for endpoint",
    )
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--stream", action="store_true", help="Stream response tokens to stdout")
    parser.add_argument("--dry-run", action="store_true", help="Skip endpoint calls")
    return parser.parse_args()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def call_reason2(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    video_uri: str,
    timeout_sec: int,
    stream: bool,
    episode_id: str,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": video_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": 512,
        "temperature": 0,
    }
    if stream:
        payload["stream"] = True

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    if not stream:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")

        parsed = json.loads(raw)
        text = parsed["choices"][0]["message"]["content"]
        extracted = extract_json_object(text)
        if extracted is None:
            raise ValueError("Model response did not contain parseable JSON")
        return extracted

    accumulated_text: List[str] = []
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            delta_content = delta.get("content", "")
            if isinstance(delta_content, str):
                text_piece = delta_content
            elif isinstance(delta_content, list):
                text_piece = "".join(
                    str(part.get("text", ""))
                    for part in delta_content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            else:
                text_piece = ""
            if text_piece:
                accumulated_text.append(text_piece)
                sys.stdout.write(f"[stream:{episode_id}] {text_piece}")
                sys.stdout.flush()
    if accumulated_text:
        sys.stdout.write("\n")
        sys.stdout.flush()

    text = "".join(accumulated_text)
    extracted = extract_json_object(text)
    if extracted is None:
        raise ValueError("Model response did not contain parseable JSON")
    return extracted


def default_failed_result(error: str) -> Dict[str, Any]:
    return {
        "quality_score": 1,
        "keep": False,
        "step_segments": {
            "pick_clothes": {"start_sec": 0.0, "end_sec": 0.0, "success": False, "notes": "not_scored"},
            "load_washer": {"start_sec": 0.0, "end_sec": 0.0, "success": False, "notes": "not_scored"},
            "start_washer": {"start_sec": 0.0, "end_sec": 0.0, "success": False, "notes": "not_scored"},
        },
        "failure_tags": ["other"],
        "summary": f"reason2_error: {error}",
    }


def main() -> None:
    args = parse_args()

    if not args.dry_run and (not args.endpoint or not args.api_key):
        raise ValueError("--endpoint and --api-key (or env vars) are required unless --dry-run is used")

    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    rows = load_jsonl(args.input_jsonl)
    output: List[Dict[str, Any]] = []

    for row in rows:
        item = dict(row)
        if args.dry_run:
            item["reason2_score"] = {
                "quality_score": 0,
                "keep": False,
                "step_segments": {
                    "pick_clothes": {"start_sec": 0.0, "end_sec": 0.0, "success": False, "notes": "dry_run"},
                    "load_washer": {"start_sec": 0.0, "end_sec": 0.0, "success": False, "notes": "dry_run"},
                    "start_washer": {"start_sec": 0.0, "end_sec": 0.0, "success": False, "notes": "dry_run"},
                },
                "failure_tags": ["other"],
                "summary": "dry_run",
            }
        else:
            try:
                item["reason2_score"] = call_reason2(
                    endpoint=args.endpoint,
                    api_key=args.api_key,
                    model=args.model,
                    prompt=prompt,
                    video_uri=item["video_uri"],
                    timeout_sec=args.timeout_sec,
                    stream=args.stream,
                    episode_id=str(item.get("episode_id", "unknown_episode")),
                )
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                detail = f"{exc}; body={body[:1000]}" if body else str(exc)
                item["reason2_score"] = default_failed_result(detail)
            except (KeyError, ValueError, urllib.error.URLError) as exc:
                item["reason2_score"] = default_failed_result(str(exc))

        output.append(item)

    write_jsonl(args.output_jsonl, output)
    kept = sum(1 for row in output if row.get("reason2_score", {}).get("keep"))
    print(f"Curated {len(output)} episodes, kept {kept}")


if __name__ == "__main__":
    main()
