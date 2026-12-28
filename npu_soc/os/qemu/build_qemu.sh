#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# QEMU with the NPU coprocessor on the ZCU102 and a time per processor: build/os/qemu/qemu-system-aarch64, build/os/timing.so
# Needs glib, pixman, ninja, python3 and pkg-config. The sources come from scripts/fetch_deps.sh os.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); H=$ROOT/npu_soc/os/qemu; Q=$ROOT/third_party/qemu-11.1.4; B=$ROOT/build/os/qemu
P=$Q/.npu_patched                       # the patch that has been applied
if ! cmp -s "$H/qemu.patch" "$P"; then
  [ ! -e "$P" ] || [ -s "$P" ] || { echo "$Q has the patch of an earlier version: delete that folder and run scripts/fetch_deps.sh os again"; exit 1; }
  [ ! -s "$P" ] || patch -s -R -d "$Q" -p1 < "$P"
  rm -f "$P"; patch -d "$Q" -p1 < "$H/qemu.patch"; cp "$H/qemu.patch" "$P"
fi
for f in "$H/npu_cop_dev.c:hw/misc" "$H/npu_rtl.h:hw/misc" "$H/icount-model.c:accel/tcg"; do cmp -s "${f%:*}" "$Q/${f#*:}/$(basename "${f%:*}")" || cp "${f%:*}" "$Q/${f#*:}/"; done
mkdir -p "$B"; cd "$B"
[ -f build.ninja ] || "$Q/configure" --target-list=aarch64-softmmu --without-default-features --enable-system --enable-tcg --enable-plugins --enable-pixman \
  --enable-fdt=internal --disable-werror --enable-download --disable-docs --disable-tools --disable-guest-agent > configure.log 2>&1 || { tail -15 configure.log; exit 1; }
ninja -j "${JOBS:-8}" qemu-system-aarch64 > ninja.log 2>&1 || { grep -A5 "error" ninja.log | head -30; exit 1; }
[ "$(uname)" = Darwin ] && U="-undefined dynamic_lookup" || U=
cc -shared -fPIC -O2 -Wall $U -I"$Q/include/plugins" $(pkg-config --cflags glib-2.0) -o ../timing.so "$H/timing.c" $(pkg-config --libs glib-2.0)
./qemu-system-aarch64 --version | head -1
