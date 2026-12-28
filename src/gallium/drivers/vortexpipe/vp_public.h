/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 */

#ifndef VP_PUBLIC_H
#define VP_PUBLIC_H

#ifdef __cplusplus
extern "C" {
#endif

struct pipe_screen;
struct sw_winsys;

#ifdef VP_HACKRTCORE
#include <stdbool.h>
struct pipe_memory_allocation;
bool vp_separate_host_memory(struct pipe_screen *screen);
void vp_bind_host_uniform(struct pipe_screen *screen, struct pipe_memory_allocation *allocation);
bool vp_submit_host_uniforms(struct pipe_screen *screen);
#endif

struct pipe_screen *
vortexpipe_create_screen(struct sw_winsys *winsys);

#ifdef __cplusplus
}
#endif

#endif /* VP_PUBLIC_H */
