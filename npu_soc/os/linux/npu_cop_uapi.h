/* SPDX-License-Identifier: GPL-2.0-only WITH Linux-syscall-note OR Apache-2.0 */
/* /dev/npuN: the interface between npu_cop_drv.c and programs. One process at a time has the NPU: its on-chip memory keeps constants between lists. */
#ifndef NPU_COP_UAPI_H_
#define NPU_COP_UAPI_H_
#include <linux/ioctl.h>
#include <linux/types.h>

struct npu_cop_info {
	__u32 id, config, config2, version;	/* registers */
	__u32 clock_hz;				/* 0: unknown */
	__u32 coherent;				/* 1: buffers are cached, the NPU sees the caches; 0: buffers are uncached */
};
struct npu_cop_buffer {				/* memory for the NPU; it becomes the next region (0 .. 3). mmap() it at this offset */
	__u64 bytes;				/* in; rounded up to pages */
	__u64 offset;				/* out */
	__u32 region;				/* out */
	__u32 pad;
};
struct npu_cop_run {
	__u32 region;				/* the command list: 64-byte aligned, inside a buffer */
	__u32 words;
	__u64 offset;
	__u32 timeout_us;			/* then the list is aborted; at most 10 s */
	__u32 poll_us;				/* watch the NPU for so long before sleeping, at most 10 ms: faster for short lists, but occupies the processor */
	__u32 cycles;				/* out: clock cycles of the NPU */
	__u32 error;				/* out: STATUS[11:8]; 6: aborted */
	__u32 count;				/* out: command words done */
	__u32 pad;
};
struct npu_cop_reg { __u32 reg, value; };	/* read-only registers below 0x40 */

#define NPU_COP_INFO	_IOR('N', 0, struct npu_cop_info)
#define NPU_COP_ALLOC	_IOWR('N', 1, struct npu_cop_buffer)
#define NPU_COP_RUN	_IOWR('N', 2, struct npu_cop_run)
#define NPU_COP_READ	_IOWR('N', 3, struct npu_cop_reg)
#endif
