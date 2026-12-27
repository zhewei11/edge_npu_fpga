/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * The NPU coprocessor (npu_soc/rtl/cop) in the programmable logic of the zcu102 machine: not a model of it, but its RTL, compiled
 * by Verilator into a library (npu_rtl.h) and run in step with the virtual clock.
 *
 *   -M xlnx-zcu102,npu0=<library>[,npu1=<library>]      registers at 0xa0000000 / 0xa0010000 (M_AXI_HPM0_FPD), interrupts pl_ps_irq0[0] / [1]
 *   -global npu-cop.freq=100000000  .latency=40 (cycles from a read request to its first word)  .step=25 (cycles per event)
 *   -global npu-cop.trace=<file>    "<ns> <NPU> D <words>" doorbell, "I" interrupt rises, "A" software clears it, "X" abort
 */
#include "qemu/osdep.h"
#include "qemu/error-report.h"
#include "qemu/module.h"
#include "qemu/timer.h"
#include "qapi/error.h"
#include "hw/core/irq.h"
#include "hw/core/qdev-properties.h"
#include "hw/core/sysbus.h"
#include "exec/icount.h"
#include "system/memory.h"
#include <dlfcn.h>
#include "npu_rtl.h"

#define TYPE_NPU_COP "npu-cop"
OBJECT_DECLARE_SIMPLE_TYPE(NpuCop, NPU_COP)

enum { STATUS = 0x08, IRQ_STATUS = 0x10, DOORBELL = 0x20 };

struct NpuCop {
    SysBusDevice parent_obj;

    MemoryRegion iomem, *dram;
    qemu_irq irq;
    QEMUTimer *timer;
    const npu_rtl_api *rtl;
    void *npu;
    char *path, *trace;
    uint32_t freq, latency, step, index;
    bool running;               /* the RTL is clocked only while it has something to do */
    int level;
    int64_t t0;                 /* the RTL's cycle c0 was at this time */
    uint64_t c0;
};

static FILE *trace_file;

static void event(NpuCop *s, char what, uint32_t value)
{
    if (trace_file) {
        fprintf(trace_file, "%" PRId64 " %u %c %u\n", qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL), s->index, what, value);
    }
}

static void dma_access(uint64_t address, uint32_t bytes, int write)
{
    if (icount_model_dma) {
        icount_model_dma(address, bytes, write);
    }
}

/* Clock the RTL until now. */
static void catch_up(NpuCop *s)
{
    int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    int level;

    if (s->running) {
        uint64_t target = s->c0 + muldiv64(MAX(now - s->t0, 0), s->freq, NANOSECONDS_PER_SECOND);

        while (s->rtl->now(s->npu) < target) {
            s->rtl->run(s->npu, target - s->rtl->now(s->npu));
        }
    }
    level = s->rtl->irq(s->npu);
    if (level != s->level) {
        s->level = level;
        if (level) {
            event(s, 'I', 0);
        }
        qemu_set_irq(s->irq, level);
    }
}

static void next_event(NpuCop *s)
{
    if (s->running && s->level && s->rtl->idle(s->npu)) {
        s->running = false;
    }
    if (s->running) {
        timer_mod(s->timer, qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + muldiv64(s->step, NANOSECONDS_PER_SECOND, s->freq));
    } else {
        timer_del(s->timer);
    }
}

static void tick(void *opaque)
{
    NpuCop *s = opaque;

    catch_up(s);
    next_event(s);
}

static uint64_t npu_cop_read(void *opaque, hwaddr reg, unsigned size)
{
    NpuCop *s = opaque;
    uint32_t v;

    catch_up(s);
    v = s->rtl->read(s->npu, reg);
    if (reg == STATUS && !(v & 15) && s->running && s->rtl->idle(s->npu)) {     /* software that polls, without interrupts */
        s->running = false;
        timer_del(s->timer);
    }
    return v;
}

static void npu_cop_write(void *opaque, hwaddr reg, uint64_t value, unsigned size)
{
    NpuCop *s = opaque;
    bool start = reg == DOORBELL || (reg == STATUS && (value & 1));

    catch_up(s);
    if (start) {
        event(s, reg == DOORBELL ? 'D' : 'X', value);
    } else if (reg == IRQ_STATUS) {
        event(s, 'A', value);
    }
    if (start && !s->running) {
        s->running = true;
        s->t0 = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
        s->c0 = s->rtl->now(s->npu);
    }
    s->rtl->write(s->npu, reg, value);
    catch_up(s);
    next_event(s);
}

static const MemoryRegionOps npu_cop_ops = {
    .read = npu_cop_read,
    .write = npu_cop_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

static void npu_cop_realize(DeviceState *dev, Error **errp)
{
    NpuCop *s = NPU_COP(dev);
    static unsigned count;
    const npu_rtl_api *(*get)(void);
    void *lib;

    if (!s->path || !s->dram) {
        error_setg(errp, "npu-cop: needs rtl= and dram=");
        return;
    }
    lib = dlopen(s->path, RTLD_NOW | RTLD_LOCAL);
    get = lib ? (const npu_rtl_api *(*)(void))dlsym(lib, "npu_rtl") : NULL;
    if (!get) {
        error_setg(errp, "npu-cop: %s", dlerror());
        return;
    }
    s->index = count++;
    if (s->trace && !trace_file) {
        trace_file = fopen(s->trace, "w");
    }
    s->rtl = get();
    s->npu = s->rtl->open(memory_region_get_ram_ptr(s->dram), MIN(memory_region_size(s->dram), 0x80000000), s->latency);
    s->rtl->on_access(s->npu, dma_access);
    s->timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, tick, s);
    memory_region_init_io(&s->iomem, OBJECT(dev), &npu_cop_ops, s, "npu-cop", 0x1000);
    sysbus_init_mmio(SYS_BUS_DEVICE(dev), &s->iomem);
    sysbus_init_irq(SYS_BUS_DEVICE(dev), &s->irq);
}

static const Property npu_cop_properties[] = {
    DEFINE_PROP_STRING("rtl", NpuCop, path),
    DEFINE_PROP_STRING("trace", NpuCop, trace),
    DEFINE_PROP_UINT32("freq", NpuCop, freq, 100000000),
    DEFINE_PROP_UINT32("latency", NpuCop, latency, 40),
    DEFINE_PROP_UINT32("step", NpuCop, step, 25),
    DEFINE_PROP_LINK("dram", NpuCop, dram, TYPE_MEMORY_REGION, MemoryRegion *),
};

static void npu_cop_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->realize = npu_cop_realize;
    device_class_set_props(dc, npu_cop_properties);
}

static const TypeInfo npu_cop_info = {
    .name = TYPE_NPU_COP,
    .parent = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(NpuCop),
    .class_init = npu_cop_class_init,
};

static void npu_cop_register(void)
{
    type_register_static(&npu_cop_info);
}

type_init(npu_cop_register)
