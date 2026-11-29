#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  read -r -s -p "DeepSeek API key (not saved): " DEEPSEEK_API_KEY
  echo
  export DEEPSEEK_API_KEY
fi
read -r -p "Cumulative budget cap in USD (including previous attempts): " audit_budget
read -r -p "Current maximum input/cache-miss price, USD per million tokens: " audit_input_rate
read -r -p "Current maximum output price, USD per million tokens: " audit_output_rate
python3 audit.py run --workers 16 --max-usd "$audit_budget" \
  --input-usd-per-million "$audit_input_rate" --output-usd-per-million "$audit_output_rate" "$@"
python3 audit.py report
