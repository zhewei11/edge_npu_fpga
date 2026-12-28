#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Inside the container (os/build_linux.sh): kernel, driver module and device tree of one variant.   build_kernel.sh voluntary|rt
set -euo pipefail
K=/work/linux-6.18.71; D=/src/npu_soc/os/linux; O=/work/$1; OUT=/out/linux/$1; mkdir -p "$O" "$OUT"
[ -d $K ] || tar xJf /src/build/os/dl/linux-6.18.71.tar.xz -C /work
cat $D/kernel.config "$D/$1.config" > "$O/fragment"
cmp -s "$O/fragment" "$O/fragment.done" || { make -s -C $K O="$O" KCONFIG_ALLCONFIG="$O/fragment" allnoconfig
  while read -r l; do case $l in CONFIG_*=n) ! grep -q "^${l%=n}=" "$O/.config" ;; CONFIG_*) grep -qxF "$l" "$O/.config" ;; esac || echo "not in the kernel: $l"; done < "$O/fragment"; }
make -s -j "${JOBS:-8}" -C $K O="$O" Image modules_prepare
cp "$O/fragment" "$O/fragment.done"
mkdir -p "$O/npu"; cp $D/npu_cop_drv.c $D/npu_cop_uapi.h $D/r5_link_drv.c $D/Kbuild "$O/npu/"
make -s -C "$O" M="$O/npu" KBUILD_MODPOST_WARN=1 W=1 modules
cp "$O/arch/arm64/boot/Image" "$O/npu/npu_cop_drv.ko" "$O/npu/r5_link_drv.ko" "$O/.config" "$OUT/"
tree() { cpp -nostdinc -undef -x assembler-with-cpp "${@:3}" "$D/$1" | dtc -q -@ -I dts -O dtb -o "$OUT/$2" -; }
tree zcu102_qemu.dts zcu102_qemu.dtb; tree zcu102_qemu.dts zcu102_qemu_r5.dtb -DWITH_R5; tree npu_cop.dtso npu_cop.dtbo; tree r5_link.dtso r5_link.dtbo
ls -la "$OUT" | awk 'NR > 3 {print $5, $9}'
