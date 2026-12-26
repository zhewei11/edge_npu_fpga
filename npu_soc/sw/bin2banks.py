# SPDX-License-Identifier: Apache-2.0
"""fw.bin -> <base>0.hex .. <base>7.hex: one byte lane of the 64-bit on-chip memory per file."""
import sys

data = open(sys.argv[1], "rb").read()
data += bytes(-len(data) % 8)
for lane in range(8):
    with open(f"{sys.argv[2]}{lane}.hex", "w") as f:
        f.writelines(f"{b:02x}\n" for b in data[lane::8])
