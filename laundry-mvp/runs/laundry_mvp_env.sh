#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 robot01-kannalakshmanan
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

# Source this file in each new shell:
#   source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Use: source scripts/examples/laundry-mvp/runs/laundry_mvp_env.sh"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ENV="${SCRIPT_DIR}/laundry_mvp_env.local.sh"

if [[ -f "${LOCAL_ENV}" ]]; then
  # shellcheck source=/dev/null
  source "${LOCAL_ENV}"
fi

# Keep HF token env names in sync for callers that expect one or the other.
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi
if [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" && -z "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN="${HUGGING_FACE_HUB_TOKEN}"
fi

export LAUNDRY_MVP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

laundry_mvp_env_check() {
  local missing=()
  local required=(
    NEBIUS_HOST
    NEBIUS_USER
    SSH_KEY_PATH
    HF_TOKEN
    VLLM_ENDPOINT
    VLLM_API_KEY
  )

  for key in "${required[@]}"; do
    if [[ -z "${!key:-}" ]]; then
      missing+=("${key}")
    fi
  done

  if (( ${#missing[@]} > 0 )); then
    echo "Laundry MVP env missing: ${missing[*]}"
    return 1
  fi

  echo "Laundry MVP env OK"
  return 0
}

laundry_mvp_env_check_demo() {
  local missing=()
  local required=(
    NEBIUS_HOST
    NEBIUS_USER
    SSH_KEY_PATH
    NEBIUS_PREDICT_ROOT
    HF_TOKEN
    VLLM_ENDPOINT
    VLLM_API_KEY
  )

  for key in "${required[@]}"; do
    if [[ -z "${!key:-}" ]]; then
      missing+=("${key}")
    fi
  done

  if (( ${#missing[@]} > 0 )); then
    echo "Laundry MVP demo env missing: ${missing[*]}"
    return 1
  fi

  echo "Laundry MVP demo env OK"
  return 0
}

echo "Loaded laundry MVP env helpers."
echo "If needed, create ${LOCAL_ENV} from laundry_mvp_env.local.example.sh."
echo "Run: laundry_mvp_env_check"
echo "Demo: laundry_mvp_env_check_demo"
