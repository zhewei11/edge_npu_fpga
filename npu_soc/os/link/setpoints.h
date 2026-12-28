/* SPDX-License-Identifier: Apache-2.0
 * From targets that come 60 times per second, late or not at all to a setpoint for every step of the control loop. Runs on the Cortex-R5.
 * What Linux sends is not trusted: a target that is too old or has an impossible value is refused as a whole, no setpoint moves faster than the limit, and if
 * no new target comes in time everything stays where it is. */
#ifndef SETPOINTS_H_
#define SETPOINTS_H_
#include "link_messages.h"

typedef struct {
  float now[LINK_VALUES], to[LINK_VALUES];
  float low, high;                      /* of every value */
  float limit;                          /* the largest change in one step */
  uint32_t period_us;
  uint32_t left, valid;                 /* steps until the target is reached, and until it is too old */
  uint32_t status;                      /* LINK_IDLE: targets are refused */
} setpoints_t;
enum { SETPOINTS_MAX_VALID_US = 1000000 };      /* whatever the target says */

/* now[]: where the machine is at the moment; the application fills it in before. */
static inline void setpoints_init(setpoints_t *s, uint32_t period_us, float low, float high, float limit) {
  s->low = low, s->high = high, s->limit = limit, s->period_us = period_us, s->left = 1, s->valid = 0, s->status = LINK_IDLE;
  for (int i = 0; i < LINK_VALUES; i++) s->to[i] = s->now[i];
}
/* Stop here. status: LINK_HOLD goes on with the next target, LINK_IDLE does not. */
static inline void setpoints_stop(setpoints_t *s, uint32_t status) { s->status = status, s->valid = 0; }
static inline int setpoints_limit(setpoints_t *s, float limit, float most) { return limit > 0 && limit <= most ? s->limit = limit, 1 : 0; }     /* 0: refused, also for NaN */
/* The age of a target at the beginning of this step, us. It may have been written a little later than that: 0. The largest number: from another clock, or very old. */
static inline uint32_t setpoints_age(uint64_t now, uint64_t stamp) {
  const int64_t age = (int64_t)(now - stamp);
  if (age < 0 && age > -(LINK_HZ / 1000)) return 0;
  return (uint64_t)age >> 32 ? UINT32_MAX : (uint32_t)age / (LINK_HZ / 1000000);
}
/* 0: refused. Also when it was too old before it came: Linux may have stood still between the picture and the target */
static inline int setpoints_target(setpoints_t *s, const link_target_t *t, uint32_t age_us) {
  const uint32_t valid = t->valid_us < SETPOINTS_MAX_VALID_US ? t->valid_us : SETPOINTS_MAX_VALID_US;
  if (s->status == LINK_IDLE || age_us >= valid) return 0;
  for (int i = 0; i < LINK_VALUES; i++) if (!(t->value[i] >= s->low && t->value[i] <= s->high)) return 0;       /* also for NaN */
  for (int i = 0; i < LINK_VALUES; i++) s->to[i] = t->value[i];
  s->left = t->reach_us / s->period_us, s->left += !s->left, s->valid = (valid - age_us) / s->period_us, s->valid += !s->valid;
  return s->status = LINK_RUN, 1;
}
/* Once in every step, after the new target if there is one. */
static inline void setpoints_step(setpoints_t *s) {
  if (s->status != LINK_RUN) return;
  if (!s->valid--) { setpoints_stop(s, LINK_HOLD); return; }
  const float part = 1.0f / (float)s->left;
  for (int i = 0; i < LINK_VALUES; i++) {
    const float way = s->to[i] - s->now[i], d = way * part;
    if (d > s->limit) s->now[i] += s->limit;
    else if (d < -s->limit) s->now[i] -= s->limit;
    else s->now[i] = s->left == 1 ? s->to[i] : s->now[i] + d;
  }
  s->left -= s->left > 1;
}
#endif
