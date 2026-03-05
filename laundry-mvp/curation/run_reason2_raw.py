#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_PROMPT = (
    "Describe exactly what happens in this video in full detail: scene layout, camera perspective, "
    "robot embodiment, step-by-step action timeline, likely intent, errors/failures, ambiguities, "
    "and confidence. Return natural language only."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Cosmos Reason2 on a video URL and save full raw output (without curation schema coercion)"
    )
    parser.add_argument("--video-url", required=True, help="Direct video URL (e.g., HF resolve/main/*.mp4)")
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Path to save raw output JSON",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Free-form analysis prompt",
    )
    parser.add_argument("--model", default="nvidia/Cosmos-Reason2-8B")
    parser.add_argument("--endpoint", default=os.getenv("VLLM_ENDPOINT", ""))
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY", ""))
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stream", action="store_true", help="Stream response tokens live to stdout")
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_payload(args: argparse.Namespace) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": args.video_url}},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.stream:
        payload["stream"] = True
    return payload


def run_non_stream(args: argparse.Namespace, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        args.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {args.api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"_raw_text": raw}
    return {
        "mode": "non_stream",
        "video_url": args.video_url,
        "prompt": args.prompt,
        "request_payload": payload,
        "response": parsed,
    }


def run_stream(args: argparse.Namespace, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        args.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {args.api_key}",
        },
        method="POST",
    )

    sse_events: List[str] = []
    accumulated_text: List[str] = []
    finish_reason = None

    with urllib.request.urlopen(req, timeout=args.timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            sse_events.append(data_str)
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            finish_reason = choice.get("finish_reason", finish_reason)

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
                sys.stdout.write(text_piece)
                sys.stdout.flush()

    if accumulated_text:
        sys.stdout.write("\n")
        sys.stdout.flush()

    return {
        "mode": "stream",
        "video_url": args.video_url,
        "prompt": args.prompt,
        "request_payload": payload,
        "assistant_text": "".join(accumulated_text),
        "finish_reason": finish_reason,
        "sse_event_count": len(sse_events),
        "sse_events": sse_events,
    }


def main() -> None:
    args = parse_args()
    if not args.endpoint or not args.api_key:
        raise ValueError("--endpoint and --api-key (or VLLM_ENDPOINT/VLLM_API_KEY) are required")

    payload = build_payload(args)
    ensure_parent(args.output_json)

    if args.stream:
        result = run_stream(args, payload)
    else:
        result = run_non_stream(args, payload)
        print(json.dumps(result.get("response", {}), indent=2, ensure_ascii=True))

    args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Saved raw Reason2 output: {args.output_json}")


if __name__ == "__main__":
    main()
