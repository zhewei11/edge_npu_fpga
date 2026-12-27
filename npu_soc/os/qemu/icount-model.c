/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Time for a heterogeneous multiprocessor in -icount mode (added to QEMU by qemu.patch, used with the plugin timing.c).
 *
 * QEMU's instruction clock counts all processors into one clock, so two busy processors each run at half speed, and every
 * instruction takes the same time. With this model
 *   - each processor has its own time; the one that is furthest behind runs next, at most `quantum` ahead of the others;
 *   - an instruction takes what the plugin says for this processor, plus the stalls the plugin reports (cache misses ..);
 *   - device timers fire when the processors have reached them.
 * The virtual clock always shows the time of the processor that is running, so it may step back by up to the quantum when
 * another one takes over.
 */
#include "qemu/osdep.h"
#include "qemu/atomic.h"
#include "qemu/main-loop.h"
#include "qemu/seqlock.h"
#include "qemu/timer.h"
#include "hw/core/cpu.h"
#include "system/cpus.h"
#include "system/runstate.h"
#include "exec/icount.h"
#include "system/cpu-timers-internal.h"

enum { CPUS = 16, QUANTUM = 500 /* ns */, SLICE = 1000000 /* ns */ };

typedef struct Core {
    int64_t time;                   /* where this processor has got to, ns; valid while it is not running */
    int64_t limit;                  /* of the current slice, ps */
    uint64_t ps;                    /* less than 1 ns */
    uint64_t stall;                 /* since the last icount_update(), ps */
    uint32_t insn;                  /* ps per instruction */
    bool idle, woken;
} Core;

bool icount_model;
void (*icount_model_dma)(uint64_t address, uint32_t bytes, bool write);
static Core core[CPUS];

void icount_model_speed(unsigned cpu, uint32_t ps)
{
    icount_model = true;
    core[cpu].insn = ps;
}

static int64_t clock_now(void)
{
    return qatomic_read(&timers_state.qemu_icount_bias);
}

static void clock_set(int64_t t)
{
    seqlock_write_lock(&timers_state.vm_clock_seqlock, &timers_state.vm_clock_lock);
    qatomic_set(&timers_state.qemu_icount_bias, t);
    seqlock_write_unlock(&timers_state.vm_clock_seqlock, &timers_state.vm_clock_lock);
}

/* The time of so many instructions and of the stalls since the last call; the caller holds the clock's lock. */
int64_t icount_model_advance(CPUState *cpu, int64_t executed)
{
    Core *c = &core[cpu->cpu_index];
    uint64_t ps = c->ps + (uint64_t)executed * c->insn + c->stall;

    c->limit -= executed * c->insn + c->stall;
    c->stall = 0;
    c->ps = ps % 1000;
    return ps / 1000;
}

/* From a callback of the plugin: the current instruction takes this much longer. */
void icount_model_stall(CPUState *cpu, uint32_t ps)
{
    Core *c = &core[cpu->cpu_index];
    int64_t executed = cpu->icount_budget - (cpu->neg.icount_decr.u16.low + cpu->icount_extra);

    c->stall += ps;
    if (executed * c->insn + (int64_t)c->stall >= c->limit) {        /* the slice is over: leave after this block */
        qatomic_store_release(&cpu->exit_request, true);
        qatomic_store_release(&cpu->neg.icount_decr.u16.high, -1);
    }
}

/* An interrupt for a processor that sleeps: it goes on from now. */
void icount_model_wake(CPUState *cpu)
{
    Core *c = &core[cpu->cpu_index];

    if (cpu->halted && c->idle && !c->woken) {
        c->time = MAX(c->time, icount_get());
        c->woken = true;
    }
}

/* All processors sleep: the clock goes on to the next timer, without the detour through the main loop. False: there is none. */
bool icount_model_sleep(void)
{
    int64_t ns = runstate_is_running() ? qemu_clock_deadline_ns_all(QEMU_CLOCK_VIRTUAL, QEMU_TIMER_ATTR_ALL) : -1;

    if (ns > 0) {
        clock_set(clock_now() + ns);
    }
    return ns >= 0;
}

/* The processor to run next; the clock shows its time. NULL: all are idle. */
CPUState *icount_model_next(void)
{
    static CPUState *last;
    CPUState *cpu, *best = NULL;
    int64_t now = clock_now();

    if (last) {
        core[last->cpu_index].time = MAX(core[last->cpu_index].time, now);
    }
    CPU_FOREACH(cpu) {
        Core *c = &core[cpu->cpu_index];

        if (cpu_thread_is_idle(cpu)) {
            if (!c->idle) {
                c->idle = true;
                c->woken = false;
            }
            continue;
        }
        if (c->idle) {
            c->idle = false;
            if (!c->woken) {
                c->time = MAX(c->time, now);
            }
        }
        if (!best || c->time < core[best->cpu_index].time) {
            best = cpu;
        }
    }
    if (best && best != last) {
        clock_set(core[best->cpu_index].time);
    }
    last = best;
    return best;
}

/* Instructions until the next event, or until this processor is too far ahead of the others. */
int64_t icount_model_budget(CPUState *cpu)
{
    Core *c = &core[cpu->cpu_index];
    int64_t ns = qemu_clock_deadline_ns_all(QEMU_CLOCK_VIRTUAL, QEMU_TIMER_ATTR_ALL);
    CPUState *other;

    if (ns < 0 || ns > SLICE) {
        ns = SLICE;
    }
    if (ns) {
        CPU_FOREACH(other) {
            const Core *o = &core[other->cpu_index];

            if (other != cpu && !o->idle) {
                ns = MIN(ns, MAX(o->time + QUANTUM - c->time, 1));
            }
        }
    }
    c->limit = ns * 1000;
    return ns ? MAX(c->limit / c->insn, 1) : 0;
}
