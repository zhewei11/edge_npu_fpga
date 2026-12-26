#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# check_llm.sh <model> <tokenizer>: 200 tokens from the PC build of the INT8 engine against the float model
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); Z=$ROOT/build/npu/zoo; D=$ROOT/build/npu/bench/$1_check; mkdir -p "$D"; : > "$D/empty"
make -s -C "$ROOT/npu_soc/sw" host APP=llm_app MODEL="$Z/$1.llm" IMAGE="$D/empty" H="$D/host" STEPS=200
"$D/host/llm_app" < /dev/null > "$D/ref.txt"
echo "$1: $("$ROOT/build/npu_venv/bin/python" "$ROOT/npu_soc/model/llm.py" check "$Z/$1.bin" "$Z/$2.bin" "$D/ref.txt" | head -1)"
