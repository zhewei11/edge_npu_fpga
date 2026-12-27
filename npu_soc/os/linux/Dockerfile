# SPDX-License-Identifier: Apache-2.0
# Builds the Linux kernel, the NPU driver and the user-space programs for the Cortex-A53 (npu_soc/os/build_linux.sh). An arm64 image: on an x86
# computer Docker needs its emulation of arm64.
FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ make bc bison flex libssl-dev libelf-dev cpio kmod xz-utils \
      device-tree-compiler python3 perl rsync ca-certificates file sparse && rm -rf /var/lib/apt/lists/*
