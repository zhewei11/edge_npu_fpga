/* SPDX-License-Identifier: Apache-2.0 */
/* Minimal <linux/types.h> replacement so the NVDLA KMD firmware
 * (third_party/nvdla-sw/kmd/firmware) builds bare-metal / on a host. */
#ifndef NVDLA_BM_COMPAT_LINUX_TYPES_H_
#define NVDLA_BM_COMPAT_LINUX_TYPES_H_
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#ifndef __packed
#define __packed __attribute__((packed))
#endif
#ifndef __aligned
#define __aligned(x) __attribute__((aligned(x)))
#endif
#endif
