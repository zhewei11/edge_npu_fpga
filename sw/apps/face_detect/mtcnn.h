/*
 * MTCNN face detection on NVDLA nv_small (portable C: X-HEEP and host co-sim).
 * Mirrors tools/model/mtcnn_ref.py (the golden model). SPDX-License-Identifier: Apache-2.0
 */
#ifndef MTCNN_H_
#define MTCNN_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef MTCNN_MAX_CAND
#define MTCNN_MAX_CAND 256 /* P-Net candidates kept per frame (after per-scale NMS) */
#endif
#define MTCNN_MAX_RNET 32
#define MTCNN_MAX_ONET 8

typedef struct {
  float x1, y1, x2, y2, score;
  float reg[4];
} mtcnn_box_t;

typedef struct {
  mtcnn_box_t box;
  float pts[10]; /* x1..x5, y1..y5 */
} mtcnn_face_t;

typedef struct {
  uint32_t pnet_boxes, rnet_in, rnet_boxes, onet_in, faces;
  uint64_t t_pnet_pre, t_pnet_dla, t_pnet_post; /* nvdla_hal_time() units */
  uint64_t t_rnet, t_onet, t_total;
  uint64_t t_dla;                                /* sum of all NVDLA runs   */
} mtcnn_stats_t;

/* frame: H x W x 3 RGB, row stride = 3*W, CPU readable (on X-HEEP it lives in
 * the NVDLA tensor memory, see DLA_BUF_FRAME_ADDR). Returns #faces (<= max_faces). */
int mtcnn_detect(const uint8_t *frame, int h, int w, mtcnn_face_t *faces, int max_faces,
                 mtcnn_stats_t *stats);

#ifdef __cplusplus
}
#endif
#endif
