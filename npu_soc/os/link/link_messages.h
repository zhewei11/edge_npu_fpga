/* SPDX-License-Identifier: Apache-2.0
 * What Linux and the firmware tell each other (link.h carries it). Change this file for your application and build both sides again: if one of them is older,
 * LINK_LAYOUT differs and they refuse to work together. Only 32-bit words, floats and pairs of words; every size is a multiple of 32 bytes. */
#ifndef LINK_MESSAGES_H_
#define LINK_MESSAGES_H_
#include <stdint.h>

enum { LINK_VERSION = 1 };              /* add 1 when a field gets another meaning and the sizes stay the same */
enum { LINK_VALUES = 32 };              /* setpoints, for example one per joint */
enum { LINK_HZ = 100000000 };           /* rate of the time stamps: the system counter of the chip (100 MHz on the ZCU102), which both sides read */
enum { LINK_RING_STATES = 64 };         /* the firmware interrupts Linux once per so many states, for programs that log them */
enum { LINK_TARGETS = 4, LINK_COMMANDS = 16, LINK_STATES = 1024 };     /* items in the rings, powers of 2; states: about 1 s at 1 kHz */

typedef struct {                        /* Linux -> firmware, e.g. 60 times per second: where to go. Only the newest one matters */
  uint32_t check;                       /* written by link.h */
  uint32_t mode;                        /* free for the application */
  uint32_t reach_us;                    /* be there after this time */
  uint32_t valid_us;                    /* so long after its stamp it counts. Then the firmware holds its position, if no newer one has come */
  uint64_t stamp;                       /* when it was measured, for example when the picture was taken: link_time() */
  uint32_t spare[2];
  float value[LINK_VALUES];
} link_target_t;

typedef struct {                        /* Linux -> firmware: each one is executed once, in order, and answered */
  uint32_t check;                       /* written by link.h */
  uint32_t what;                        /* LINK_CMD_* */
  uint32_t arg[6];
} link_command_t;
enum {
  LINK_CMD_PING,                        /* nothing */
  LINK_CMD_START,                       /* follow the targets from now on; before, and after STOP, they are refused */
  LINK_CMD_STOP,
  LINK_CMD_LIMIT,                       /* arg[0], a float: how fast a setpoint may move, per second */
  LINK_CMD_QUIT, LINK_CMD_STALL, LINK_CMD_RESTART                       /* for tests: end the loop; do nothing for arg[0] us; start again */
};

typedef struct { uint32_t what, error, arg[6]; } link_result_t;        /* the answer to the command with the same number. error 0: done; arg[4], arg[5]: when */

enum { LINK_IDLE, LINK_RUN, LINK_HOLD };                                /* HOLD: there is no valid target. In IDLE and HOLD the setpoints stay where they are */
typedef struct {                        /* firmware -> Linux, every step */
  uint64_t stamp;                       /* start of this step: link_time() */
  uint32_t step;                        /* since the firmware has started; written by link.h, as the next three */
  uint32_t session;                     /* the program it works with, 0: none */
  uint32_t target;                      /* the newest target it has taken, 1 = the first one of this session; 0: none yet */
  uint32_t rejected;                    /* targets and commands whose check was wrong */
  uint32_t status;                      /* LINK_IDLE .. */
  uint32_t target_us;                   /* from the stamp of this target until it was taken; 0xffffffff: more than 42 s, or the stamp is from another clock */
  uint32_t late_ns, took_ns;            /* this step began so long after the timer; the step before took so long */
  uint32_t overruns;                    /* steps that ended after the next one should have begun */
  uint32_t refused;                     /* targets that were too old, or with impossible values, or while the status was IDLE */
  uint32_t spare[4];
  float value[LINK_VALUES];             /* setpoints of this step */
  float extra[16];                      /* free for the application: sensors, outputs of the network */
} link_state_t;
#endif
