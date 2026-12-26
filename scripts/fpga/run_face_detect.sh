#!/usr/bin/env bash
# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# Run MTCNN face detection on the ZCU104 (bitstream already programmed: make fpga-program).
#
#   scripts/fpga/run_face_detect.sh [image.jpg]          (default: models/mtcnn/src/test1.jpg)
#
# Hardware: X-HEEP's ESL programmer (FT4232H) on the PMOD that carries X-HEEP's JTAG + UART
# (pins: third_party/x-heep/hw/fpga/xheep_fpga_support/constraints/zcu104/pin_assign.xdc).
#
# Steps
#   1. image -> 320x240 RGB frame + fp32 reference faces   (tools/sim/cosim_check.py prep)
#   2. OpenOCD with X-HEEP's esl-programmer config          (skip with OPENOCD=0 if already running)
#   3. GDB over JTAG: load the ELF, write dla_image.bin to the tensor memory (0xC0000000) and the
#      frame to DLA_BUF_FRAME_ADDR, run to _exit
#   4. if UART=/dev/... is given, record the 9600-baud console and compare the faces with the
#      fp32 reference (cosim_check.py app --uart)
#
# Environment
#   ELF=build/xheep_app/face_detect_nvdla.elf   (make app TARGET=zcu104)
#   UART=/dev/ttyUSB2 (Linux) | /dev/cu.usbserial-XXXX2 (macOS)   X-HEEP UART channel of the FT4232H
#   OPENOCD=1  OPENOCD_CFG=<cfg>  GDB=<riscv gdb>
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${1:-$ROOT/models/mtcnn/src/test1.jpg}
ELF=${ELF:-$ROOT/build/xheep_app/face_detect_nvdla.elf}
DLA_IMAGE=${DLA_IMAGE:-$ROOT/build/dla_image/dla_image.bin}
NETS_H=$ROOT/build/dla_image/dla_nets.h
OUT=$ROOT/build/fpga/run
OPENOCD=${OPENOCD:-1}
OPENOCD_CFG=${OPENOCD_CFG:-$ROOT/third_party/x-heep/tb/core-v-mini-mcu-esl-programmer.cfg}
GDB=${GDB:-$(ls "$ROOT"/toolchain/xpack-riscv-none-elf-gcc-*/bin/riscv-none-elf-gdb 2>/dev/null | head -1)}
PY=${PY:-$ROOT/.venv/bin/python}
mkdir -p "$OUT"

for f in "$ELF" "$DLA_IMAGE" "$NETS_H" "$IMG"; do
  [ -f "$f" ] || { echo "missing $f (see README: make dla-image / make app)"; exit 1; }
done
[ -x "$GDB" ] || { echo "RISC-V gdb not found (set GDB=)"; exit 1; }

# 1. frame
name=$(basename "${IMG%.*}")
"$PY" "$ROOT/tools/sim/cosim_check.py" prep --images "$IMG" --out "$OUT/frames" > "$OUT/prep.log"
FRAME=$OUT/frames/$name.rgb
REF=$OUT/frames/$name.ref.json
FRAME_ADDR=$(awk '/#define DLA_BUF_FRAME_ADDR/ {sub(/u$/, "", $3); print $3}' "$NETS_H")
echo "[run] frame $FRAME -> $FRAME_ADDR (fp32 reference: $REF)"

# 2. OpenOCD
cleanup() { [ -n "${OCD_PID:-}" ] && kill "$OCD_PID" 2>/dev/null || true
            [ -n "${UART_PID:-}" ] && kill "$UART_PID" 2>/dev/null || true; }
trap cleanup EXIT
if [ "$OPENOCD" = 1 ]; then
  openocd -f "$OPENOCD_CFG" > "$OUT/openocd.log" 2>&1 &
  OCD_PID=$!
  for _ in $(seq 30); do grep -q "Ready for Remote Connections" "$OUT/openocd.log" && break; sleep 1; done
  grep -q "Ready for Remote Connections" "$OUT/openocd.log" || { cat "$OUT/openocd.log"; exit 1; }
fi

# 4a. UART capture (9600 8N1, X-HEEP TARGET=zcu104)
if [ -n "${UART:-}" ]; then
  if stty -F "$UART" 9600 raw -echo 2>/dev/null || stty -f "$UART" 9600 raw -echo; then :; fi
  cat "$UART" > "$OUT/uart.log" &
  UART_PID=$!
fi

# 3. GDB: load and run
cat > "$OUT/run.gdb" <<EOF
set pagination off
set confirm off
set remotetimeout 2000
target remote localhost:3333
monitor reset halt
load
restore $DLA_IMAGE binary 0xC0000000
restore $FRAME binary $FRAME_ADDR
printf "tensor memory: image word0 0x%08x, frame word0 0x%08x\n", *(unsigned *)0xC0000000, *(unsigned *)$FRAME_ADDR
break _exit
continue
printf "app exit code %d\n", \$a0
detach
quit
EOF
echo "[run] loading $(basename "$ELF") + $(du -h "$DLA_IMAGE" | cut -f1) DLA image over JTAG (takes a few minutes at 1 MHz TCK)"
"$GDB" -nx -batch -x "$OUT/run.gdb" "$ELF" 2>&1 | tee "$OUT/gdb.log"

# 4b. result
if [ -n "${UART:-}" ]; then
  sleep 2
  echo "---- UART"; cat "$OUT/uart.log"
  "$PY" "$ROOT/tools/sim/cosim_check.py" app --uart "$OUT/uart.log" --ref "$REF"
else
  echo "[run] no UART= given: read the console with e.g."
  echo "      picocom -b 9600 -r -l --imap lfcrlf /dev/ttyUSB2 | tee $OUT/uart.log"
  echo "      then: $PY tools/sim/cosim_check.py app --uart $OUT/uart.log --ref $REF"
fi
