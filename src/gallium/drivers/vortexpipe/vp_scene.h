/* SPDX-License-Identifier: MIT */
#ifndef VP_SCENE_H
#define VP_SCENE_H

#include <stdint.h>
#include "util/mesa-blake3.h"

#ifdef __cplusplus
extern "C" {
#endif
struct vp_as_ctx;
unsigned vp_instance_blas_stride(void);
uint64_t vp_as_resident_address(struct vp_as_ctx *ctx, const void *source, uint8_t *bytes,
                                uint32_t size, const blake3_hash blas_key);
uint64_t vp_as_cached_blas(struct vp_as_ctx *ctx, const void *source,
                           const blake3_hash key, uint32_t *size,
                  uint8_t *root, uint32_t root_size);
uint8_t *vp_build_scene(struct vp_as_ctx *ctx, const void *acceleration_structure, uint32_t *size);
#ifdef __cplusplus
}
#endif

#endif
