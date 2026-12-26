#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Generate text on the simulated SoC and compare tokens and logits with the PC build.
#   run_llm.sh <name> <model.llm> chip|sdram|uart [command.raw ...]     STEPS= prompt + generated tokens, MCYC= cycle limit
# chip: model linked into on-chip memory. sdram: model preloaded in SDRAM, weights streamed by DMA.
# uart: SDRAM starts empty, the model is sent over the UART first. command.raw: further prompts (llm.py prompt).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); N=$ROOT/build/npu; NAME=$1; MODEL=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); MODE=$3; shift 3
D=$N/bench/$NAME; V=(APP=llm_app STEPS="${STEPS:-12}" IMAGE="$D/empty"); SIM=${SIM:-$N/soc_sim}; mkdir -p "$D/fw"; : > "$D/empty"
CMD=(); for c in "$@"; do CMD+=("$(cd "$(dirname "$c")" && pwd)/$(basename "$c")"); done
if [ "$MODE" = chip ]; then FV=(MODEL="$MODEL")
else SIM=${DRAM_SIM:-$N/soc_dram_sim}; FV=(MODEL="$D/empty" SOC="$SIM" XDEFS=-DLLM_IN_SDRAM); fi
{ make -s -C "$ROOT/npu_soc/sw" fw "${V[@]}" "${FV[@]}" OUT="$D/fw" && make -s -C "$ROOT/npu_soc/sw" host "${V[@]}" MODEL="$MODEL" H="$D/host"; } > "$D/build.log" 2>&1 \
  || { echo "$NAME: build failed"; tail -5 "$D/build.log"; exit 1; }
cd "$D/fw"; rm -f ./*.init; ln -sf "$SIM"/gateware/npu_soc_mem.init .
if [ "$MODE" = sdram ]; then "$ROOT/npu_soc/sim/sdram_image.sh" "$MODEL" .; fi
cat ${CMD[@]+"${CMD[@]}"} /dev/null | ../host/llm_app > ../ref.txt
if [ "$MODE" = uart ]; then
  python3 -c 'import struct,sys; d=open(sys.argv[1],"rb").read(); open("load.raw","wb").write(b"L"+struct.pack("<I",len(d))+d)' "$MODEL"
  # the first "done" comes from the firmware finding no model
  CMD=(load.raw ${CMD[@]+"${CMD[@]}"})
fi
"$SIM/obj/Vnpu_soc" -m "${MCYC:-80}" ${CMD[@]+"${CMD[@]}"} > ../soc.txt 2> ../sim.txt || { echo "$NAME: simulation failed: $(tail -1 ../sim.txt)"; tail -3 ../soc.txt; exit 1; }
pick() { grep -aE '^(tokens|hash)' "$1"; }
if [ "$MODE" = uart ]; then diff <(pick ../ref.txt | tail -n +3) <(pick ../soc.txt); else diff <(pick ../ref.txt) <(pick ../soc.txt); fi > ../diff.txt \
  || { echo "$NAME: MISMATCH"; cut -c1-300 ../diff.txt; exit 1; }
echo "$NAME: $(grep -ac '^tokens' ../soc.txt) text(s), tokens and logits bit-exact; $(grep -a '^time' ../soc.txt | tail -1); $(cat ../sim.txt)"
