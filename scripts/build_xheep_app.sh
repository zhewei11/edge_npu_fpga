#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the RISC-V application (NVDLA firmware + nvdla_bm + MTCNN) with X-HEEP's own app flow.
#
#   scripts/build_xheep_app.sh                       # face detection app
#   TARGET=sim APP_FLAGS="-DAPP_NET_TEST=5" APP=nvdla_net_test scripts/build_xheep_app.sh
#
# X-HEEP's CMake globs every source/header under sw/applications/<APP>/ (following
# symlinks), so the sources are staged as symlinks in build/xheep_app/<APP>/ and that
# folder is linked into the X-HEEP tree. Output: build/xheep_app/<APP>.elf
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
XHEEP="$ROOT/third_party/x-heep"
KMD="$ROOT/third_party/nvdla-sw/kmd"
APP="${APP:-face_detect_nvdla}"
APP_FLAGS="${APP_FLAGS:-}"
TARGET="${TARGET:-zcu104}"   # zcu104 (15 MHz, UART 9600) or sim (RTL simulation)
RISCV_XHEEP="${RISCV_XHEEP:-$(ls -d "$ROOT"/toolchain/xpack-riscv-none-elf-gcc-* 2>/dev/null | tail -1)}"
[ -x "$RISCV_XHEEP/bin/riscv-none-elf-gcc" ] || { echo "RISC-V GCC not found (set RISCV_XHEEP, see scripts/fetch_deps.sh)"; exit 1; }
PREFIX="$(basename "$(ls "$RISCV_XHEEP"/bin/*-elf-gcc | head -1)" | sed 's/elf-gcc$//')"
[ -f "$ROOT/build/dla_image/dla_nets.c" ] || { echo "run tools/nvdla/pack.py first (make dla-image)"; exit 1; }

STAGE="$ROOT/build/xheep_app/$APP"
rm -rf "$STAGE"
mkdir -p "$STAGE/nvdla_fw" "$STAGE/linux"
lnk() { for f in "$@"; do ln -s "$f" "$STAGE/${DEST:-}$(basename "$f")"; done; }

lnk "$ROOT/sw/apps/face_detect/main.c" "$ROOT/sw/apps/face_detect/mtcnn.c" "$ROOT/sw/apps/face_detect/mtcnn.h"
lnk "$ROOT/sw/nvdla_bm/nvdla_bm.c" "$ROOT/sw/nvdla_bm/nvdla_bm.h" "$ROOT/sw/nvdla_bm/nvdla_bm_hal.h" \
    "$ROOT/sw/nvdla_bm/hal_xheep.c"
lnk "$ROOT/build/dla_image/dla_nets.c" "$ROOT/build/dla_image/dla_nets.h"
DEST=nvdla_fw/ lnk "$KMD"/firmware/*.c "$KMD"/firmware/*.h "$KMD"/firmware/include/*.h "$KMD"/include/*.h
DEST=linux/ lnk "$ROOT/sw/nvdla_bm/compat/linux/types.h"

ln -sfn "$STAGE" "$XHEEP/sw/applications/$APP"

# The NVDLA KMD firmware mixes `int` and `int32_t` in prototypes, definitions and function
# pointer tables. That is fine where int32_t is int (x86/arm hosts, aarch64 Linux) but
# riscv32-elf newlib defines int32_t as `long`. Both are 32-bit with the same calling
# convention on RV32, so the whole program is built with int32_t == int instead of
# patching the firmware.
INT32_FIX='-U__INT32_TYPE__ -D__INT32_TYPE__=int -U__UINT32_TYPE__ -D__UINT32_TYPE__=unsigned'  # 'unsigned' == 'unsigned int'

# X-HEEP's memory report calls plain `readelf` (not on macOS): use the toolchain's.
mkdir -p "$ROOT/build/shims"
ln -sf "$RISCV_XHEEP/bin/${PREFIX}elf-readelf" "$ROOT/build/shims/readelf"

export PATH="$XHEEP/.venv/bin:$ROOT/build/shims:$PATH"
make -C "$XHEEP" app PROJECT="$APP" TARGET="$TARGET" RISCV_XHEEP="$RISCV_XHEEP" COMPILER_PREFIX="$PREFIX" \
  ARCH=rv32imc_zicsr \
  COMPILER_FLAGS="$INT32_FIX -DDLA_2_CONFIG -I$STAGE -I$STAGE/nvdla_fw $APP_FLAGS"

cp "$XHEEP/sw/build/main.elf" "$ROOT/build/xheep_app/$APP.elf"
"$RISCV_XHEEP/bin/${PREFIX}elf-size" "$ROOT/build/xheep_app/$APP.elf"
echo "-> build/xheep_app/$APP.elf"
