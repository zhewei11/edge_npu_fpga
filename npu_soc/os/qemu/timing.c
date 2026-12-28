/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * QEMU plugin: how long the processors of a Zynq UltraScale+ take (Cortex-A53, Cortex-R5F). With QEMU's time per processor (icount-model.c)
 * it decides when things happen, so firmware and operating system see the latencies of caches, DRAM and registers.
 *
 * An estimate, not a pipeline simulation: a cost per class of instruction, plus caches, TLB, DRAM and device accesses. The parameters are
 * calibrated with published measurements (docs/npu_firmware.md); every one can be set:  -plugin timing.so,<name>=<value>,..
 *
 *   Cortex-A53: 32 KB I (2 ways), 32 KB D (4 ways), 64-byte lines, 1 MB L2 shared by all A53 (16 ways), 512-entry TLB (4 ways), stride prefetcher
 *   Cortex-R5:  32 KB I and D (4 ways), 32-byte lines, no L2, no TLB; TCM at 0 .. 0x3ffff without wait states
 *
 * Not modelled: contention of processors and NPU for DRAM, branch prediction per branch (an average is in the branch cost), dependencies between
 * instructions. The report at the end counts what happened.
 *
 * It also checks what QEMU cannot show: QEMU has no caches, so firmware for the R5, whose data cache neither the NPU nor the A53 sees, would work here
 * without any cache maintenance and fail on the board. The rules for each line of the R5's DRAM, whatever its cache holds at the moment:
 *   - the NPU and the A53 must not read or write a line that the R5 has changed in its cache and not cleaned since;
 *   - the R5 must not use a line through its cache that the NPU or the A53 has written and that has not been invalidated since (it may have been fetched
 *     speculatively);
 *   - a line that the R5 has changed must not be invalidated without cleaning it;
 *   - the A53 must not use the R5's DRAM through its own cache.
 * What is cached and what is not comes from the page tables and from the R5's memory protection unit.
 */
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { CPUS = 6, FIRST_R5 = 4, WAYS = 16 };
enum { ALU, LOAD, STORE, BRANCH, MUL, DIV, FP, FDIV, SYS, BARRIER, CACHEOP, EXC, CLASSES };

/* ---------------------------------------------------------------- parameters; times in ps, costs in 1/100 cycle */
typedef struct Kind {
    uint32_t mhz;
    uint32_t cost[CLASSES];
    uint32_t dram, seq;             /* a cache line from DRAM: anywhere; the next one of a stream; ns */
    uint32_t l2;                    /* a line from the L2 cache, ns */
    uint32_t walk;                  /* TLB miss, ns */
    uint32_t nc_load, nc_store;     /* uncached DRAM, ns: up to 32 bytes; a store does not wait for its answer (it takes as long as a load), a barrier after it does */
    uint32_t pl, gic, dev;          /* registers: programmable logic, interrupt controller, other; loads, ns */
    uint32_t post;                  /* stores to registers do not wait for the answer: percent of a load */
    uint32_t irq;                   /* from the interrupt to the first instruction of its handler, ns */
    uint32_t wb;                    /* cache maintenance: a changed line goes to DRAM, ns */
} Kind;
static Kind kind[2] = {
    /*          ALU LOAD STORE BR  MUL DIV  FP  FDIV SYS BARR CACHE EXC */
    { 1200, {  60, 110, 80, 140, 130, 800, 130, 1200, 200, 2000, 1200, 2500 }, 130, 28, 13, 25, 130, 12, 180, 70, 150, 40, 60, 0 },
    {  500, {  75, 110, 90, 150, 120, 900, 130, 1500, 200, 1000,  300, 2000 }, 260, 200, 0, 0, 260, 40, 220, 50, 160, 40, 60, 20 },
};
static uint32_t scale = 100;            /* percent, all instruction costs */
static uint32_t base[2];                /* ps that QEMU adds for each instruction; the rest comes as a stall */
static uint32_t ps_cost[2][CLASSES];
static uint64_t tcm_end = 0x40000;      /* R5 */

/* ---------------------------------------------------------------- caches */
typedef struct Cache {
    uint32_t sets, ways, line;          /* log2 of the line size */
    uint64_t *tag;                      /* [set * ways + way]; the most recently used first; line address + 1 */
    uint64_t *phys;
} Cache;
typedef struct Core {
    Cache i, d, tlb, pages;             /* pages: a shortcut to the TLB, 4 KB each */
    uint64_t last_i, last_d;            /* shortcuts */
    uint64_t stream[4];                 /* next line of a stream */
    uint64_t burst, burst_block;        /* uncached: the next address of a burst, and the instruction in this execution of its block */
    const void *burst_insn;
    uint64_t posted;                    /* the last uncached store is done then */
    unsigned victim;
    uint64_t insns, blocks, loads, stores, i_miss, d_miss, l2_miss, seq, tlb_miss, nc, io, irqs, stall, by_class[CLASSES];
} Core;
static Core core[CPUS];
static Cache l2;

static void cache_new(Cache *c, uint32_t bytes, uint32_t ways, uint32_t line)
{
    c->ways = ways, c->line = line, c->sets = (bytes >> line) / ways;
    c->tag = g_new0(uint64_t, c->sets * ways);
    c->phys = g_new0(uint64_t, c->sets * ways);
}

/* Is the line there? If not, it takes the place of the least recently used one. */
static bool lookup(Cache *c, uint64_t line, uint64_t phys)
{
    uint64_t *t = c->tag + (line & (c->sets - 1)) * c->ways, *p = c->phys + (t - c->tag), key = line + 1, old, oldp;
    uint32_t w = 0;

    if (t[0] == key) {
        return true;
    }
    while (w < c->ways - 1 && t[w] != key) {
        w++;
    }
    old = t[w], oldp = p[w];
    for (; w; w--) {
        t[w] = t[w - 1], p[w] = p[w - 1];
    }
    t[0] = key, p[0] = old == key ? oldp : phys;
    return old == key;
}

static bool contains(const Cache *c, uint64_t line)
{
    const uint64_t *t = c->tag + (line & (c->sets - 1)) * c->ways;

    for (uint32_t w = 0; w < c->ways; w++) {
        if (t[w] == line + 1) {
            return true;
        }
    }
    return false;
}

static void drop(Cache *c, uint64_t set, uint64_t phys)
{
    uint64_t *t = c->tag + (set & (c->sets - 1)) * c->ways, *p = c->phys + (t - c->tag);

    for (uint32_t w = 0; w < c->ways; w++) {
        if (t[w] && p[w] == phys) {
            t[w] = 0;
        }
    }
}

/* ---------------------------------------------------------------- the R5's cache and the NPU */
enum { CHANGED = 1, OTHER_WROTE = 2 };                                  /* flags of a line; above them the number of the flush after which they were set */
static const uint64_t r5_dram = 0x60000000, r5_dram_end = 0x80000000;
static uint32_t *lines;                                                 /* one for each 32 bytes */
static uint32_t flushes = 1, valid_from = 1;                            /* a flush of the whole cache clears all flags that were set before it began */
static uint32_t flushed[32], n_flushed;                                 /* sets and ways of the one that is going on */
static uint64_t cleaned, dropped, wrong[5];
static uint8_t r5_cached[512];                                          /* for each megabyte: 1 yes, 2 no, 0 not known yet */
static struct qemu_plugin_register *r5_reg[16];

static uint32_t *line_flags(uint64_t a)
{
    uint32_t *f = &lines[(a - r5_dram) >> 5];

    if (*f >> 2 < valid_from) {
        *f = flushes << 2;
    }
    return f;
}

static void set_flag(uint32_t *f, uint32_t flag)
{
    *f = (*f & 3) | flag | flushes << 2;
}

static void violation(int rule, uint64_t a)
{
    static const char *const what[5] = { "the NPU or the A53 reads a line that the R5 has changed and not cleaned", "the NPU or the A53 writes a line that the R5 has changed and not cleaned",
                                         "the R5 uses a line that the NPU or the A53 has written, without invalidating it", "a changed line is invalidated without cleaning it",
                                         "the A53 uses memory of the R5 through its cache" };

    if (wrong[rule]++ < 5) {
        g_autofree char *s = g_strdup_printf("cache: %s: %08" PRIx64 "\n", what[rule], a);

        qemu_plugin_outs(s);
    }
}

/* The NPU or the A53 reads or writes a line of the R5's DRAM. */
static void other(uint64_t a, bool write)
{
    uint32_t *f;

    if (!lines || a < r5_dram || a >= r5_dram_end) {
        return;
    }
    f = line_flags(a);
    if (*f & CHANGED) {
        violation(write, a);
        *f &= ~CHANGED;
    }
    if (write) {
        set_flag(f, OTHER_WROTE);
    }
}

/* The NPU has read or written DRAM. The A53's caches have lost lines that were written, by coherency hardware; the R5's by the driver's maintenance. */
static void dma(uint64_t address, uint32_t bytes, bool write)
{
    for (uint64_t a = address & ~31ull; a < address + bytes; a += 32) {
        other(a, write);
        for (int i = 0; write && i < FIRST_R5; i++) {
            Cache *d = &core[i].d;
            const uint64_t line = a >> d->line;

            for (uint32_t s = 0; s < 1u << d->line; s += 1) {          /* the set comes from the virtual address: any bits above the page offset */
                const uint64_t set = (line & (0xfff >> d->line)) | (uint64_t)s << (12 - d->line);

                if (set >= d->sets) {
                    break;
                }
                drop(d, set, line);
            }
            core[i].last_d = 0;
        }
        if (write && !(a & 63)) {
            drop(&l2, a >> l2.line, a >> l2.line);
        }
    }
}

static void stall(Core *c, uint32_t ps)
{
    c->stall += ps;
    qemu_plugin_time_stall(ps);
}

static uint64_t now(const Core *c, bool r5)                             /* without the time it slept */
{
    return c->insns * base[r5] + c->stall;
}

/* A device, or memory that is not cached: ARM's format of attributes, MAIR_EL1 */
static bool uncached(const struct qemu_plugin_hwaddr *h)
{
    return !(qemu_plugin_hwaddr_arm_attrs(h) >> 4 & 0xb);
}

static void uncached_access(Core *c, bool r5, uint64_t a, uint32_t bytes, bool store, const void *insn)
{
    const bool same = a == c->burst && a & 31 && insn == c->burst_insn && c->blocks == c->burst_block;

    c->burst = a + bytes, c->burst_insn = insn, c->burst_block = c->blocks;
    if (!same) {
        c->nc++;
        stall(c, (store ? kind[r5].nc_store : kind[r5].nc_load) * 1000);
        if (store) {
            c->posted = now(c, r5) + kind[r5].nc_load * 1000;
        }
    }
}

static void barrier_cb(unsigned int cpu, void *udata)
{
    Core *c = &core[cpu];
    const uint64_t t = now(c, cpu >= FIRST_R5);

    if (c->posted > t) {
        stall(c, (uint32_t)(c->posted - t));
    }
}

/* The R5 changes its memory protection unit or switches it on. */
static void mpu_cb(unsigned int cpu, void *udata)
{
    memset(r5_cached, 0, sizeof r5_cached);
}

/* A line from DRAM; the A53 fetches streams ahead. */
static uint32_t dram_line(Core *c, const Kind *k, uint64_t line)
{
    for (int i = 0; i < 4; i++) {
        if (c->stream[i] == line) {
            c->stream[i] = line + 1;
            c->seq++;
            return k->seq * 1000;
        }
    }
    c->stream[c->victim++ & 3] = line + 1;
    return k->dram * 1000;
}

static void fill_ps(unsigned cpu, uint64_t phys)
{
    Core *c = &core[cpu];
    const Kind *k = &kind[cpu >= FIRST_R5];

    if (cpu >= FIRST_R5) {
        stall(c, dram_line(c, k, phys >> c->d.line));
    } else if (lookup(&l2, phys >> l2.line, phys >> l2.line)) {
        stall(c, k->l2 * 1000);
    } else {
        c->l2_miss++;
        stall(c, dram_line(c, k, phys >> l2.line));
    }
}

/* The R5 executes a cache instruction; op: CRm << 4 | opcode 2, its operand is in register rt. */
static void cache_op(unsigned int cpu, void *udata)
{
    const uint32_t op = (uint32_t)(uintptr_t)udata >> 4, rt = (uintptr_t)udata & 15;
    static GByteArray *buffer;
    Core *c = &core[cpu];
    uint32_t v, *f;

    if (cpu < FIRST_R5 || !lines) {
        return;
    }
    buffer = g_byte_array_set_size(buffer ? buffer : g_byte_array_new(), 0);
    if (!r5_reg[rt] || !qemu_plugin_read_register(r5_reg[rt], buffer) || buffer->len < 4) {
        return;
    }
    memcpy(&v, buffer->data, 4);
    c->last_d = 0;
    if (op == 0xe2) {                                                   /* clean and invalidate one way of one set */
        const uint32_t set = v >> 5 & 255, way = v >> 30, bit = set * 4 + way;
        uint64_t *t = &c->d.tag[bit];

        if (*t && (*t - 1) << 5 >= r5_dram && (*t - 1) << 5 < r5_dram_end && *line_flags((*t - 1) << 5) & CHANGED) {
            cleaned++;
            stall(c, kind[1].wb * 1000);
        }
        *t = 0;
        if (!n_flushed) {
            flushes++;
        }
        if (!(flushed[bit / 32] >> bit % 32 & 1)) {
            flushed[bit / 32] |= 1u << bit % 32;
            if (++n_flushed == 1024) {
                valid_from = flushes, n_flushed = 0;
                memset(flushed, 0, sizeof flushed);
            }
        }
        return;
    }
    if ((op != 0xa1 && op != 0xe1 && op != 0x61) || v < r5_dram || v >= r5_dram_end) {
        return;
    }
    f = line_flags(v);
    if (op == 0x61) {                                                   /* invalidate */
        if (*f & CHANGED) {
            violation(3, v & ~31u);
        }
        *f &= ~3u;
        dropped++;
    } else {                                                            /* clean, clean and invalidate */
        if (*f & CHANGED && contains(&c->d, v >> 5)) {
            stall(c, kind[1].wb * 1000);
        }
        cleaned += *f & CHANGED;
        *f &= op == 0xe1 ? ~3u : ~(uint32_t)CHANGED;
    }
    if (op != 0xa1) {
        drop(&c->d, v >> 5, v >> 5);
    }
}

static uint32_t register_ns(const Kind *k, uint64_t a)
{
    return a >= 0x80000000 && a < 0xc0000000 ? k->pl : a >= 0xf9000000 && a < 0xf9100000 ? k->gic : k->dev;
}

static void access_cb(unsigned int cpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata)
{
    Core *c = &core[cpu];
    const bool r5 = cpu >= FIRST_R5, store = qemu_plugin_mem_is_store(info);
    const Kind *k = &kind[r5];
    const uint64_t line = vaddr >> c->d.line;
    const uint32_t bytes = 1u << qemu_plugin_mem_size_shift(info);
    const struct qemu_plugin_hwaddr *h;
    uint64_t phys;

    store ? c->stores++ : c->loads++;
    if (r5 && vaddr >= r5_dram && vaddr < r5_dram_end) {
        uint8_t *cached = &r5_cached[(vaddr - r5_dram) >> 20];
        uint32_t *f = line_flags(vaddr);

        if (!*cached) {
            h = qemu_plugin_get_hwaddr(info, vaddr);
            *cached = h && uncached(h) ? 2 : 1;
        }
        if (*cached == 2) {
            uncached_access(c, true, vaddr, bytes, store, udata);
            return;
        }
        if (*f & OTHER_WROTE) {
            violation(2, vaddr);
            *f &= ~OTHER_WROTE;
        }
        if (store && !(*f & CHANGED)) {
            set_flag(f, CHANGED);
        }
    }
    if (line + 1 == c->last_d) {
        return;
    }
    if (r5 && vaddr < tcm_end) {
        return;
    }
    if (!r5 && !lookup(&c->pages, vaddr >> 12, 0)) {
        h = qemu_plugin_get_hwaddr(info, vaddr);
        if (h) {
            const uint32_t bits = qemu_plugin_hwaddr_page_bits(h);

            if (!lookup(&c->tlb, vaddr >> bits | (uint64_t)bits << 56, 0)) {
                c->tlb_miss++;
                stall(c, k->walk * 1000);
            }
        }
    }
    if (contains(&c->d, line)) {
        lookup(&c->d, line, 0);
        c->last_d = line + 1;
        return;
    }
    h = qemu_plugin_get_hwaddr(info, vaddr);
    if (!h) {
        return;
    }
    phys = qemu_plugin_hwaddr_phys_addr(h);
    if (qemu_plugin_hwaddr_is_io(h)) {
        c->io++;
        stall(c, register_ns(k, phys) * (store ? k->post * 10 : 1000));
        return;
    }
    if (uncached(h)) {
        if (!r5) {
            other(phys, store);
        }
        uncached_access(c, r5, vaddr, bytes, store, udata);
        return;
    }
    if (!r5 && lines && phys >= r5_dram && phys < r5_dram_end) {
        violation(4, phys);
    }
    c->d_miss++;
    lookup(&c->d, line, phys >> c->d.line);
    c->last_d = line + 1;
    fill_ps(cpu, phys);
}

/* ---------------------------------------------------------------- code */
typedef struct Block {
    uint64_t vaddr, phys;
    uint32_t bytes, insns;
    uint32_t ps[2];                     /* A53, R5: what it takes more than `base` for each instruction; which of them runs it is known later */
    uint16_t n[2][CLASSES];
} Block;

static int class_a64(uint32_t x)
{
    if ((x & 0x3b000000) == 0x18000000 || (x & 0x0a000000) == 0x08000000) {                 /* loads and stores */
        if ((x & 0x3b000000) == 0x18000000) {
            return LOAD;
        }
        if ((x & 0x3a000000) == 0x28000000 || (x & 0x3f000000) == 0x08000000) {             /* pairs, exclusive */
            return x >> 22 & 1 ? LOAD : STORE;
        }
        if ((x & 0xbf000000) == 0x0c000000) {                                               /* SIMD structures */
            return x >> 22 & 1 ? LOAD : STORE;
        }
        return (x >> 22 & 3) || ((x >> 26 & 1) && (x >> 22 & 1)) ? LOAD : STORE;
    }
    if ((x & 0x1c000000) == 0x14000000) {                                                   /* branches, exceptions, system */
        if ((x & 0xff000000) == 0xd4000000 || x == 0xd69f03e0) {
            return EXC;
        }
        if ((x & 0xfffff01f) == 0xd503301f) {
            return BARRIER;
        }
        if ((x & 0xfff80000) == 0xd5080000 && (x >> 12 & 15) == 7) {
            return CACHEOP;
        }
        return (x & 0xff000000) == 0xd5000000 ? SYS : BRANCH;
    }
    if ((x & 0x1f000000) == 0x1b000000) {
        return MUL;
    }
    if ((x & 0x5fe0f800) == 0x1ac00800) {
        return DIV;
    }
    if ((x & 0x0e000000) == 0x0e000000) {
        return (x & 0x5f20fc00) == 0x1e201800 || (x & 0x5f3ffc00) == 0x1e21c000 ? FDIV : FP;
    }
    return ALU;
}

static int class_thumb(uint32_t x, bool wide)                                               /* wide: first half-word in the upper half */
{
    if (!wide) {
        const uint32_t h = x >> 11 & 31;

        if ((h >= 10 && h <= 19) || h == 9) {
            return (h & 1) || h == 11 || (h == 10 && (x >> 9 & 3) == 3) ? LOAD : STORE;
        }
        if ((x & 0xf600) == 0xb400) {
            return x >> 11 & 1 ? LOAD : STORE;
        }
        if ((x & 0xf000) == 0xc000) {
            return x >> 11 & 1 ? LOAD : STORE;
        }
        if ((x & 0xff00) == 0xdf00) {
            return EXC;
        }
        if ((x & 0xf000) == 0xd000 || h == 28 || (x & 0xff00) == 0x4700 || (x & 0xf500) == 0xb100) {
            return BRANCH;
        }
        return (x & 0xffc0) == 0x4340 ? MUL : ALU;
    }
    if ((x & 0xee000000) == 0xe8000000 || (x & 0xfe000000) == 0xf8000000) {                 /* load/store multiple, dual, single */
        return x >> 20 & 1 ? LOAD : STORE;
    }
    if ((x & 0xef000e00) == 0xed000a00 || (x & 0xefe00e00) == 0xec000a00 || (x & 0xee000e00) == 0xec000a00) {      /* VFP loads and stores */
        return x >> 20 & 1 ? LOAD : STORE;
    }
    if ((x & 0xef000e00) == 0xee000a00) {
        return (x & 0x0fb00e50) == 0x0e800a00 || (x & 0x0fbf0ed0) == 0x0eb10ac0 ? FDIV : FP;
    }
    if ((x & 0xffffff00) == 0xf3bf8f00) {
        return BARRIER;
    }
    if ((x & 0xff100f1f) == 0xee000f17 || (x & 0xfff00f00) == 0xee000f00) {
        return (x >> 16 & 15) == 7 ? CACHEOP : SYS;
    }
    if ((x & 0xff000000) == 0xfb000000) {
        return (x & 0xffd000f0) == 0xfb9000f0 ? DIV : MUL;
    }
    if ((x & 0xf8008000) == 0xf0008000) {
        return (x & 0xfff0d000) == 0xf3e08000 || (x & 0xffe0d000) == 0xf3808000 ? SYS : BRANCH;
    }
    return ALU;
}

static int class_arm(uint32_t x)
{
    if ((x & 0xfffffff0) == 0xf57ff040 || (x & 0xfffffff0) == 0xf57ff050 || (x & 0xfffffff0) == 0xf57ff060) {
        return BARRIER;
    }
    if ((x & 0x0f000000) == 0x0f000000) {
        return EXC;
    }
    if ((x & 0x0e000000) == 0x0a000000 || (x & 0x0ffffff0) == 0x012fff10 || (x & 0x0ffffff0) == 0x012fff30) {
        return BRANCH;
    }
    if ((x & 0x0c000000) == 0x04000000 && !((x & 0x02000010) == 0x02000010)) {
        return x >> 20 & 1 ? LOAD : STORE;
    }
    if ((x & 0x0e000000) == 0x08000000) {
        return x >> 20 & 1 ? LOAD : STORE;
    }
    if ((x & 0x0e000e00) == 0x0c000a00) {
        return x >> 20 & 1 ? LOAD : STORE;
    }
    if ((x & 0x0f000f10) == 0x0e000f10) {
        return (x >> 16 & 15) == 7 ? CACHEOP : SYS;
    }
    if ((x & 0x0f000e00) == 0x0e000a00) {
        return FP;
    }
    if ((x & 0x0f0000f0) == 0x00000090) {
        return MUL;
    }
    if ((x & 0x0fd0f0f0) == 0x0710f010) {
        return DIV;
    }
    return ALU;
}

static void block_cb(unsigned int cpu, void *udata)
{
    const Block *b = udata;
    Core *c = &core[cpu];
    const bool r5 = cpu >= FIRST_R5;
    uint32_t ps = b->ps[r5];

    c->blocks++, c->insns += b->insns;
    for (int i = 0; i < CLASSES; i++) {
        c->by_class[i] += b->n[r5][i];
    }
    if (!(r5 && b->vaddr < tcm_end)) {
        const uint64_t first = b->vaddr >> c->i.line, last = (b->vaddr + b->bytes - 1) >> c->i.line;

        for (uint64_t l = first; l <= last; l++) {
            if (l + 1 == c->last_i) {
                continue;
            }
            c->last_i = l + 1;
            if (!lookup(&c->i, l, 0)) {
                c->i_miss++;
                fill_ps(cpu, b->phys + ((l - first) << c->i.line));
            }
        }
    }
    if (ps) {
        stall(c, ps);
    }
}

static GHashTable *blocks;              /* translations of the same code again and again: keep one each */

static guint block_hash(gconstpointer p)
{
    const Block *b = p;

    return (guint)(b->vaddr * 31 + b->insns * 7 + b->phys);
}

static gboolean block_equal(gconstpointer p, gconstpointer q)
{
    return !memcmp(p, q, sizeof(Block));
}

static void translate_cb(struct qemu_plugin_tb *tb, void *userdata)
{
    const size_t n = qemu_plugin_tb_n_insns(tb);
    Block b, *kept;

    memset(&b, 0, sizeof b);
    b.vaddr = qemu_plugin_tb_vaddr(tb), b.insns = (uint32_t)n;
    qemu_plugin_translate_vaddr(b.vaddr, &b.phys);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint32_t x = 0;
        const size_t size = qemu_plugin_insn_data(insn, &x, 4);
        const int k[2] = { class_a64(x), size == 2 ? class_thumb(x & 0xffff, false)
                           : (x & 0xe000) == 0xe000 && (x & 0x1800) ? class_thumb(x << 16 | x >> 16, true) : class_arm(x) };

        b.bytes += (uint32_t)size;
        for (int j = 0; j < 2; j++) {
            b.n[j][k[j]]++;
            b.ps[j] += ps_cost[j][k[j]] - base[j];
        }
        qemu_plugin_register_vcpu_mem_cb(insn, access_cb, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, (void *)(uintptr_t)qemu_plugin_insn_vaddr(insn));
        if (k[0] == BARRIER || k[1] == BARRIER) {
            qemu_plugin_register_vcpu_insn_exec_cb(insn, barrier_cb, QEMU_PLUGIN_CB_NO_REGS, NULL);
        }
        if (lines && (k[1] == CACHEOP || k[1] == SYS) && size == 4) {
            const uint32_t y = (x & 0xe000) == 0xe000 && (x & 0x1800) ? x << 16 | x >> 16 : x;      /* MCR: the lower half is the same in ARM and Thumb */

            if (k[1] == CACHEOP) {
                qemu_plugin_register_vcpu_insn_exec_cb(insn, cache_op, QEMU_PLUGIN_CB_R_REGS, (void *)(uintptr_t)((y & 15) << 8 | (y >> 5 & 7) << 4 | (y >> 12 & 15)));
            } else if ((y & 0x0f100f10) == 0x0e000f10 && ((y >> 16 & 15) == 1 || (y >> 16 & 15) == 6)) {        /* system control, MPU regions */
                qemu_plugin_register_vcpu_insn_exec_cb(insn, mpu_cb, QEMU_PLUGIN_CB_NO_REGS, NULL);
            }
        }
    }
    kept = g_hash_table_lookup(blocks, &b);
    if (!kept) {
        kept = g_memdup2(&b, sizeof b);
        g_hash_table_add(blocks, kept);
    }
    qemu_plugin_register_vcpu_tb_exec_cb(tb, block_cb, QEMU_PLUGIN_CB_NO_REGS, kept);
}

static void interrupt_cb(unsigned int cpu, enum qemu_plugin_discon_type type, uint64_t from, uint64_t to, void *udata)
{
    core[cpu].irqs++;
    core[cpu].last_i = 0;
    stall(&core[cpu], kind[cpu >= FIRST_R5].irq * 1000);
}

static void start_cb(unsigned int cpu, void *udata)
{
    g_autoptr(GArray) regs = NULL;

    if (cpu < FIRST_R5 || lines) {
        return;
    }
    lines = g_new0(uint32_t, (r5_dram_end - r5_dram) >> 5);             /* the host gives memory only to those that are used */
    regs = qemu_plugin_get_registers();
    for (guint i = 0; i < regs->len; i++) {
        const qemu_plugin_reg_descriptor *d = &g_array_index(regs, qemu_plugin_reg_descriptor, i);
        const unsigned n = d->name[0] == 'r' ? (unsigned)atoi(d->name + 1) : 16;

        if (n < 13 && (n || d->name[1] == '0') && !r5_reg[n]) {
            r5_reg[n] = d->handle;
        }
        if (!strcmp(d->name, "lr")) {
            r5_reg[14] = d->handle;
        }
    }
}

static void report(void *p)
{
    static const char *const names[CLASSES] = { "alu", "load", "store", "branch", "mul", "div", "fp", "fdiv", "system", "barrier", "cache", "exception" };
    g_autoptr(GString) s = g_string_new("");

    for (int i = 0; i < CPUS; i++) {
        const Core *c = &core[i];

        if (!c->insns) {
            continue;
        }
        g_string_append_printf(s, "timing cpu%d: %" PRIu64 " instructions, stalls %.3f ms; misses: I %" PRIu64 ", D %" PRIu64 " of %" PRIu64
                               ", L2 %" PRIu64 ", TLB %" PRIu64 "; DRAM lines in a stream %" PRIu64 ", uncached %" PRIu64 ", registers %" PRIu64 ", interrupts %" PRIu64 ";",
                               i, c->insns, c->stall * 1e-9, c->i_miss, c->d_miss, c->loads + c->stores, c->l2_miss, c->tlb_miss, c->seq, c->nc, c->io, c->irqs);
        for (int k = 0; k < CLASSES; k++) {
            g_string_append_printf(s, " %s %" PRIu64, names[k], c->by_class[k]);
        }
        g_string_append(s, "\n");
    }
    if (lines) {
        g_string_append_printf(s, "cache: %" PRIu64 " violations; %" PRIu64 " changed lines cleaned, %" PRIu64 " invalidated, %u flushes of the whole cache\n",
                               wrong[0] + wrong[1] + wrong[2] + wrong[3] + wrong[4], cleaned, dropped, valid_from - 1);
    }
    qemu_plugin_outs(s->str);
}

static bool option(const char *name, uint32_t value)
{
    static const char *const classes[CLASSES] = { "alu", "load", "store", "branch", "mul", "div", "fp", "fdiv", "sys", "barrier", "cacheop", "exc" };
    const bool r5 = g_str_has_prefix(name, "r5_");
    Kind *k = &kind[r5];
    const char *n = name + (r5 ? 3 : 4);
    const struct { const char *name; uint32_t *p; } fields[] = {
        { "mhz", &k->mhz }, { "dram", &k->dram }, { "seq", &k->seq }, { "l2", &k->l2 }, { "walk", &k->walk }, { "nc_load", &k->nc_load }, { "nc_store", &k->nc_store },
        { "pl", &k->pl }, { "gic", &k->gic }, { "dev", &k->dev }, { "post", &k->post }, { "irq", &k->irq }, { "wb", &k->wb },
    };

    if (!strcmp(name, "scale")) {
        return scale = value, true;
    }
    if (!r5 && !g_str_has_prefix(name, "a53_")) {
        return false;
    }
    for (size_t i = 0; i < G_N_ELEMENTS(fields); i++) {
        if (!strcmp(n, fields[i].name)) {
            return *fields[i].p = value, true;
        }
    }
    for (int i = 0; i < CLASSES; i++) {
        if (!strcmp(n, classes[i])) {
            return k->cost[i] = value, true;
        }
    }
    return false;
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    for (int i = 0; i < argc; i++) {
        g_auto(GStrv) t = g_strsplit(argv[i], "=", 2);

        if (t[1] && !strcmp(t[0], "tcm")) {
            tcm_end = g_ascii_strtoull(t[1], NULL, 0);
        } else if (!t[1] || !option(t[0], (uint32_t)g_ascii_strtoull(t[1], NULL, 0))) {
            fprintf(stderr, "timing: unknown option %s\n", argv[i]);
            return -1;
        }
    }
    for (int j = 0; j < 2; j++) {
        uint32_t least = ~0u;

        for (int k = 0; k < CLASSES; k++) {
            ps_cost[j][k] = (uint32_t)((uint64_t)kind[j].cost[k] * scale * 100 / kind[j].mhz);       /* 1/100 cycle * percent -> ps */
            least = MIN(least, ps_cost[j][k]);
        }
        base[j] = least;
    }
    for (int i = 0; i < CPUS; i++) {
        const bool r5 = i >= FIRST_R5;

        cache_new(&core[i].i, 32768, r5 ? 4 : 2, r5 ? 5 : 6);
        cache_new(&core[i].d, 32768, 4, r5 ? 5 : 6);
        cache_new(&core[i].tlb, 512, 4, 0);
        cache_new(&core[i].pages, 512, 4, 0);
        qemu_plugin_time_speed((unsigned)i, base[r5]);
    }
    cache_new(&l2, 1 << 20, 16, 6);
    blocks = g_hash_table_new(block_hash, block_equal);
    qemu_plugin_time_dma_cb(dma);
    qemu_plugin_register_vcpu_init_cb(id, start_cb, NULL);
    qemu_plugin_register_vcpu_tb_trans_cb(id, translate_cb, NULL);
    qemu_plugin_register_vcpu_discon_cb(id, QEMU_PLUGIN_DISCON_INTERRUPT, interrupt_cb, NULL);
    qemu_plugin_register_atexit_cb(id, report, NULL);
    return 0;
}
