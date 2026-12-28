// SPDX-License-Identifier: Apache-2.0
// What the parts of the application share: app.cc, and link_linux.cc or link_r5.cc.
#ifndef APP_H_
#define APP_H_
#include <stdint.h>
#include "os.h"
#include "stream.h"

extern int failures;
void out(const char* format, ...) __attribute__((format(printf, 1, 2)));
const uint8_t* find(const char* name, const char* suffix, uint32_t* bytes);            // a file of the package
struct Us { char s[16]; };
Us us(uint64_t ns);                                                                     // as text, in microseconds
void spread(const char* what, uint32_t* ns, uint32_t n);                                // prints the distribution of n times; sorts them

struct Frames {                                                                         // for run_model(): what to do around the inference of every frame
  virtual void before(uint32_t frame) = 0;
  virtual void after(uint32_t frame, const uint8_t* output, uint32_t bytes) = 0;
};
void run_model(const char* name, uint32_t frames, Frames* around_each = nullptr);

struct Loop {                                                                           // a streaming network with recorded inputs
  stream_t s;
  const uint8_t *in, *ref;
  uint32_t bytes_in, bytes_out, hops;                                                   // per hop; hops in the recording
};
bool loop_open(Loop& l, const char* name);                                              // the network's memory and its command lists
int loop_hop(Loop& l, uint32_t h);                                                      // hop h of the recording: 0, or -1: the NPU has failed
bool loop_same(const Loop& l, uint32_t h);                                              // is the output the reference's?

bool link_command(const char* line);                                                    // a command for the link between Linux and the Cortex-R5? link_linux.cc, link_r5.cc
#endif
