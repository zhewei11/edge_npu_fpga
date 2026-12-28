/* SPDX-License-Identifier: Apache-2.0
 * The link between a program on Linux (Cortex-A53) and the firmware of a Cortex-R5F: shared memory, with the same code on both sides (docs/npu_link.md).
 *
 * Everything is a ring with ONE writer and any number of readers. The writer never waits and never looks at the readers: the oldest item is overwritten.
 * A reader gets a complete item or learns that it came too late. So a side that is slow, stops or crashes cannot delay the other one. The newest item is
 * "the current value" (targets, state), all items in order are a log; both come from the same ring.
 *
 * Each side writes only its own half of the memory and reads only the other one. The memory is not cached on either side: the data cache of the Cortex-R5
 * is not coherent with those of the A53. Counters are aligned 32-bit words, which both processors read and write in one piece. */
#ifndef LINK_H_
#define LINK_H_
#include <stddef.h>
#include <stdint.h>
#include "link_messages.h"
#ifdef __cplusplus
#define LINK_ASSERT(x) static_assert(x, #x)
#else
#define LINK_ASSERT(x) _Static_assert(x, #x)
#endif

/* link_test.cc replaces these. The Cortex-R5 is not in the inner shareable domain of the A53, so the barrier has to cover the full system: atomic_thread_fence()
 * and the acquire and release operations of C11 are made for threads and are not enough here. */
typedef uint32_t __attribute__((may_alias)) link_word_t;
#ifndef LINK_LOAD
#define LINK_LOAD(p) (*(const volatile uint32_t *)(p))
#define LINK_STORE(p, v) (*(volatile uint32_t *)(p) = (v))
/* 32 bytes with one instruction, which makes them one burst on the bus. From memory that is not cached, a single word takes as long as all of them, and the compiler
 * would read words: it takes a copy in C apart. */
static inline void link_line(void *to, const void *from) {
#if defined __aarch64__
  __asm volatile("ldp q30, q31, [%1]\n\tstp q30, q31, [%0]" ::"r"(to), "r"(from) : "v30", "v31", "memory");
#elif defined __arm__
  __asm volatile("ldmia %1, {r2-r6, r8, r10, r12}\n\tstmia %0, {r2-r6, r8, r10, r12}" ::"r"(to), "r"(from) : "r2", "r3", "r4", "r5", "r6", "r8", "r10", "r12", "memory");
#else
#error "link_line() for this processor"
#endif
}
#define LINK_READ(to, from) link_line(to, from)
#define LINK_WRITE(to, from) link_line(to, from)
#endif
#ifndef LINK_BARRIER
#define LINK_BARRIER(which) __asm volatile("dmb sy" ::: "memory")
#endif

/* ---------------------------------------------------------------- memory */
#define LINK_RING(type, slots) struct { uint32_t count, spare[15]; type item[slots]; }          /* count: items written so far; item n is in slot n % slots */
struct link_rpu {                       /* written by the firmware */
  uint32_t magic;                       /* LINK_MAGIC: the rest is valid */
  uint32_t layout;                      /* LINK_LAYOUT */
  uint32_t generation;                  /* another one after every start of the firmware */
  uint32_t ticket;                      /* the session number for the next program. Each number is accepted only once, also over a restart of the firmware */
  uint32_t session;                     /* the program it works with, 0: none */
  uint32_t spare[11];
  LINK_RING(link_result_t, LINK_COMMANDS) result;
  LINK_RING(link_state_t, LINK_STATES) state;
};
struct link_apu {                       /* written by the program on Linux */
  uint32_t session;                     /* the ticket it has taken. The kernel driver writes 0 when the program ends, however it ends (r5_link_drv.c) */
  uint32_t spare[15];
  LINK_RING(link_target_t, LINK_TARGETS) target;
  LINK_RING(link_command_t, LINK_COMMANDS) command;
};
enum { LINK_HALF = 512 * 1024, LINK_BYTES = 2 * LINK_HALF };                                     /* link_rpu at 0, link_apu at LINK_HALF */
enum { LINK_MAGIC = 0x314b4e4c };       /* "LNK1" */
#ifndef LINK_LAYOUT
#define LINK_LAYOUT ((uint32_t)LINK_VERSION << 28 ^ (uint32_t)sizeof(link_target_t) << 16 ^ (uint32_t)sizeof(link_state_t) << 4 ^ (uint32_t)sizeof(struct link_rpu) ^ \
                     (uint32_t)sizeof(struct link_apu) << 8)
#endif
LINK_ASSERT(sizeof(struct link_rpu) <= LINK_HALF && sizeof(struct link_apu) <= LINK_HALF);
LINK_ASSERT(sizeof(link_target_t) % 32 == 0 && sizeof(link_command_t) == 32 && sizeof(link_result_t) == 32 && sizeof(link_state_t) % 32 == 0);
LINK_ASSERT(!(LINK_TARGETS & (LINK_TARGETS - 1)) && !(LINK_COMMANDS & (LINK_COMMANDS - 1)) && !(LINK_STATES & (LINK_STATES - 1)));

/* ---------------------------------------------------------------- rings */
static inline void link_put(void *count, void *items, uint32_t slots, uint32_t bytes, uint32_t n, const void *from) {   /* n: items written before */
  char *const to = (char *)items + n % slots * bytes;
  LINK_BARRIER(1);                      /* whoever sees a part of this item in place of the oldest one also sees count = n */
  for (uint32_t i = 0; i < bytes; i += 32) LINK_WRITE(to + i, (const char *)from + i);
  LINK_BARRIER(2);                      /* whoever sees the new count also sees the whole item */
  LINK_STORE(count, n + 1);
}
/* 0: item n is in *to; -1: it does not exist yet; 1: too late, it has been overwritten. The last slots - 1 items can be read. */
static inline int link_get(const void *count, const void *items, uint32_t slots, uint32_t bytes, uint32_t n, void *to) {
  const char *const from = (const char *)items + n % slots * bytes;
  const uint32_t c = LINK_LOAD(count);
  if (c == n) return -1;
  if (c - n >= slots) return 1;
  LINK_BARRIER(3);
  for (uint32_t i = 0; i < bytes; i += 32) LINK_READ((char *)to + i, from + i);
  LINK_BARRIER(4);
  return LINK_LOAD(count) - n >= slots;
}
#define LINK_PUT(ring, n, from) link_put(&(ring)->count, (ring)->item, sizeof (ring)->item / sizeof *(ring)->item, sizeof *(ring)->item, n, from)
#define LINK_GET(ring, n, to) link_get(&(ring)->count, (ring)->item, sizeof (ring)->item / sizeof *(ring)->item, sizeof *(ring)->item, n, to)

/* The first word of what Linux sends depends on the others, on the number of the item and on the session: old items and memory that a faulty program has
 * overwritten do not pass. (Not against an attacker: whoever can write here can also compute this.) */
static inline uint32_t link_check(const void *item, uint32_t bytes, uint32_t session, uint32_t n) {
  const link_word_t *const w = (const link_word_t *)item;
  uint32_t c = session * 0x9e3779b1u ^ n;
  for (uint32_t i = 1; i < bytes / 4; i++) c = (c << 5 | c >> 27) * 5 + w[i];
  return c;
}

/* ---------------------------------------------------------------- the firmware's side */
typedef struct {
  struct link_rpu *out;
  const struct link_apu *in;
  uint32_t ticket, session;             /* session 0: nobody is there */
  uint32_t targets, commands;           /* taken in this session */
  uint32_t answers, states;             /* written */
  uint32_t rejected;
} link_r5_t;
enum { LINK_ATTACHED = 1, LINK_GONE = 2, LINK_TARGET = 4, LINK_COMMAND = 8 };

static inline uint32_t link_ticket(uint32_t last) { return last + 1 ? last + 1 : 1; }
static inline void link_start(link_r5_t *l, void *memory) {       /* after a start of the firmware; whatever was going on before is void */
  l->out = (struct link_rpu *)memory, l->in = (const struct link_apu *)((char *)memory + LINK_HALF);
  l->session = l->targets = l->commands = l->answers = l->states = l->rejected = 0, l->ticket = link_ticket(LINK_LOAD(&l->out->ticket));
  LINK_STORE(&l->out->generation, LINK_LOAD(&l->out->generation) + 1), LINK_STORE(&l->out->layout, LINK_LAYOUT);
  LINK_BARRIER(5);                      /* whoever gets the new ticket also sees the new layout */
  LINK_STORE(&l->out->ticket, l->ticket), LINK_STORE(&l->out->session, 0), LINK_STORE(&l->out->result.count, 0), LINK_STORE(&l->out->state.count, 0);
  LINK_BARRIER(6);                      /* after power-on the memory contains anything: whoever sees the magic number sees all the rest */
  LINK_STORE(&l->out->magic, LINK_MAGIC);
}
/* Once in every step of the control loop: what has Linux written? Never waits, and does at most one target (the newest) and one command, whatever Linux does.
 * The next command comes when the last one has been answered. After LINK_GONE a new program may come, which knows nothing about the old one. */
static inline int link_poll(link_r5_t *l, link_target_t *t, link_command_t *c) {
  const uint32_t s = LINK_LOAD(&l->in->session);
  uint32_t n;
  int got = 0;
  if (s != l->session) {
    if (l->session) return l->session = 0, LINK_STORE(&l->out->session, 0), LINK_GONE;
    if (s != l->ticket) return 0;       /* nobody, or a program that has not noticed the last start of the firmware */
    l->session = s, l->ticket = link_ticket(s), l->targets = l->commands = l->answers = 0;
    LINK_STORE(&l->out->ticket, l->ticket), LINK_STORE(&l->out->result.count, 0);
    LINK_BARRIER(7);                    /* whoever sees the session accepted also sees that its ticket has been used, and no old answers */
    return LINK_STORE(&l->out->session, s), LINK_ATTACHED;
  }
  if (!s) return 0;
  n = LINK_LOAD(&l->in->target.count);
  if (n && n != l->targets && !LINK_GET(&l->in->target, n - 1, t)) {
    if (link_check(t, sizeof *t, s, n - 1) == t->check) l->targets = n, got |= LINK_TARGET;
    else if (LINK_LOAD(&l->in->session) == s) l->rejected++;                                      /* else: it is from the next program */
  }
  if (l->answers == l->commands && LINK_LOAD(&l->in->command.count) != l->commands && !LINK_GET(&l->in->command, l->commands, c)) {
    if (link_check(c, sizeof *c, s, l->commands) == c->check) l->commands++, c->check = s, got |= LINK_COMMAND;
    else if (LINK_LOAD(&l->in->session) == s) l->rejected++;
  }
  return got;
}
/* Once for each command, in the same step or later. If the program that sent it has gone meanwhile, nobody gets the answer. */
static inline void link_answer(link_r5_t *l, const link_command_t *to, const link_result_t *r) {
  if (l->session && to->check == l->session && l->answers + 1 == l->commands) LINK_PUT(&l->out->result, l->answers, r), l->answers++;
}
/* Once in every step, at its end. The application fills in the other fields. */
static inline void link_report(link_r5_t *l, link_state_t *s) {
  s->step = l->states, s->session = l->session, s->target = l->targets, s->rejected = l->rejected;
  LINK_PUT(&l->out->state, l->states, s), l->states++;
}

/* ---------------------------------------------------------------- the program's side; opening, sleeping and waking up: link_linux.c. One thread at a time */
typedef struct {
  const struct link_rpu *in;
  struct link_apu *out;
  uint32_t generation, session, sent, asked;
  uint32_t next, lost;                  /* next: the state that link_next() reads; lost: states that were overwritten before */
  int fd;
} link_t;
enum { LINK_OK = 0, LINK_NOT_YET = -1, LINK_RESTARTED = -2, LINK_OTHER_LAYOUT = -3, LINK_NO_ANSWER = -4, LINK_NO_DEVICE = -5 };

static inline int link_look(link_t *l) {                         /* enough for a program that only reads: link_newest(), link_next() */
  if (LINK_LOAD(&l->in->magic) != LINK_MAGIC) return LINK_NOT_YET;
  LINK_BARRIER(8);
  if (LINK_LOAD(&l->in->layout) != LINK_LAYOUT) return LINK_OTHER_LAYOUT;
  l->generation = LINK_LOAD(&l->in->generation), l->next = LINK_LOAD(&l->in->state.count), l->lost = 0;
  return LINK_OK;
}
/* Asks for a session. link_same() becomes true within two steps of the firmware; if not (it has started again, or the ticket was used up by a program that ended
 * before it knew), ask again. Send nothing before. */
static inline int link_hello(link_t *l) {
  const uint32_t ticket = LINK_LOAD(&l->in->ticket);             /* before the layout, which barrier 8 separates from it */
  const int e = link_look(l);
  if (e) return e;
  LINK_STORE(&l->out->target.count, 0), LINK_STORE(&l->out->command.count, 0);
  LINK_BARRIER(9);                      /* whoever sees the session also sees that nothing has been sent yet */
  LINK_STORE(&l->out->session, ticket);
  return l->session = ticket, l->sent = l->asked = 0, LINK_OK;
}
static inline int link_same(const link_t *l) { return LINK_LOAD(&l->in->session) == l->session; }        /* does the firmware work with this program? */
/* Returns the number of this target; the firmware reports it as link_state_t.target. 0: it does not work with this program any more. */
static inline uint32_t link_send(link_t *l, link_target_t *t) {
  if (!link_same(l)) return 0;
  t->check = link_check(t, sizeof *t, l->session, l->sent);
  return LINK_PUT(&l->out->target, l->sent, t), ++l->sent;
}
/* LINK_NOT_YET: 15 commands wait for their answers (or the firmware is just starting again); try again later. A 16th one could not be told from one that overwrites
 * the oldest, see link_get(). For the same reason an answer has to be read before 15 newer ones have come. */
static inline int link_ask(link_t *l, link_command_t *c, uint32_t *number) {
  if (!link_same(l)) return LINK_RESTARTED;
  LINK_BARRIER(10);                     /* the answers that are counted now belong to this session */
  if (l->asked - LINK_LOAD(&l->in->result.count) >= LINK_COMMANDS - 1) return LINK_NOT_YET;
  c->check = link_check(c, sizeof *c, l->session, l->asked);
  return LINK_PUT(&l->out->command, l->asked, c), *number = l->asked++, LINK_OK;
}
static inline int link_result(const link_t *l, uint32_t number, link_result_t *r) {
  const int e = LINK_GET(&l->in->result, number, r);
  return e && (e > 0 || !link_same(l)) ? LINK_RESTARTED : e;     /* nobody but this program can cause new answers after a restart: what is there is the right one */
}
static inline int link_state(const link_t *l, uint32_t n, link_state_t *s) {                     /* as link_get(), and LINK_RESTARTED */
  const int e = LINK_GET(&l->in->state, n, s);                   /* if it contains anything from after a restart, the other generation is seen here (barriers 5 and 4) */
  return LINK_LOAD(&l->in->generation) != l->generation ? LINK_RESTARTED : e;
}
/* The state of the firmware's last step. LINK_NOT_YET: there is none; LINK_RESTARTED: the firmware has started again, call link_look() or link_hello(). */
static inline int link_newest(const link_t *l, link_state_t *s) {
  uint32_t n;
  int e;
  do n = LINK_LOAD(&l->in->state.count), e = link_state(l, n ? n - 1 : 0, s); while (e > 0);    /* again if this thread was interrupted for LINK_STATES steps */
  return e;
}
/* All states, one after the other. */
static inline int link_next(link_t *l, link_state_t *s) {
  int e;
  while ((e = link_state(l, l->next, s)) > 0) {
    const uint32_t n = LINK_LOAD(&l->in->state.count), oldest = n > LINK_STATES * 3 / 4 ? n - LINK_STATES * 3 / 4 : 0;        /* leaves some time to read it */
    if ((int32_t)(oldest - l->next) > 0) l->lost += oldest - l->next;
    l->next = oldest;
  }
  return l->next += !e, e;
}
#endif
