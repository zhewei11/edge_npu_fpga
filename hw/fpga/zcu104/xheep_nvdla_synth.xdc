# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# Synthesis-only (USED_IN_IMPLEMENTATION false). Backs up the RAM_STYLE attribute in dla_mem.sv,
# whose value comes from a parameter: the 2 MiB NVDLA tensor memory must map to UltraRAM
# (64 x URAM288 of the 96 on the XCZU7EV), leaving block RAM for X-HEEP and NVDLA's CBUF.
set_property RAM_STYLE ULTRA [get_cells -quiet -hierarchical -filter {NAME =~ "*i_nvdla_ss/i_mem/mem*"}]
