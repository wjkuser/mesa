/* SPDX-License-Identifier: MIT */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vp_private.h"
#include "vortex.h"
#include "vp_compile.h"
#include "vp_launch.h"
#include "util/log.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "nir.h"
#include "nir_builder.h"
#include "gallivm/lp_bld_jit_types.h"

static simple_mtx_t registry_lock = SIMPLE_MTX_INITIALIZER;
static struct hash_table *registry;

void vp_reg_put(const void *key, void *data)
{
   simple_mtx_lock(&registry_lock);
   if (!registry)
      registry = _mesa_pointer_hash_table_create(NULL);
   _mesa_hash_table_insert(registry, key, data);
   simple_mtx_unlock(&registry_lock);
}

void *vp_reg_get(const void *key)
{
   simple_mtx_lock(&registry_lock);
   struct hash_entry *entry = registry ? _mesa_hash_table_search(registry, key) : NULL;
   void *data = entry ? entry->data : NULL;
   simple_mtx_unlock(&registry_lock);
   return data;
}

void vp_reg_del(const void *key)
{
   simple_mtx_lock(&registry_lock);
   struct hash_entry *entry = registry ? _mesa_hash_table_search(registry, key) : NULL;
   if (entry)
      _mesa_hash_table_remove(registry, entry);
   simple_mtx_unlock(&registry_lock);
}

void vp_dbg(const char *fmt, ...)
{
   if (!getenv("VORTEXPIPE_DEBUG"))
      return;
   va_list args;
   va_start(args, fmt);
   mesa_log_v(MESA_LOG_INFO, "MESA", fmt, args);
   va_end(args);
}

static void
vp_release_image(struct vp_compute_image *image)
{
   if (image->module) {
      vx_kernel_release(image->kernel);
      vx_module_release(image->module);
   }
   vp_free_blob(image->data);
}

/* The multi-SM driver uses the single entry-point vxbin ABI. Kind 3
 * records the actual register allocation, including startup. Use memcpy
 * since the string table need not end on a word boundary. */
static unsigned
vp_image_registers(const struct vp_compute_image *image)
{
   const uint8_t *bytes = image->data;
   if (image->size < 28 || memcmp(bytes + image->size - 8, "VXSYMTAB", 8))
      return 0;
   const uint8_t *end = bytes + image->size - 12;
   uint32_t count;
   memcpy(&count, end, sizeof(count));
   if (count > (image->size - 28) / 16)
      return 0;
   for (unsigned i = 0; i < count; i++) {
      end -= 16;
      uint16_t kind;
      memcpy(&kind, end + 6, sizeof(kind));
      if (kind == 3) {
         uint64_t words;
         memcpy(&words, end + 8, sizeof(words));
         return words && words <= UINT32_MAX ? words : 0;
      }
   }
   return 0;
}

/* The register allocator can exchange spills for resident warps. Only
 * consider that trade when another group can actually use the space.
 * The busiest partition must fit its share of the entire resident set. */
static bool
vp_raygen_budget(struct vp_cso *cso, struct vp_screen *screen, unsigned threads)
{
   const struct vp_compiler_target *gpu = &screen->target;
   uint64_t cores, slots;
   if (vx_device_query(screen->dev, VX_CAPS_NUM_CORES, &cores) ||
       vx_device_query(screen->dev, VX_CAPS_NUM_WARPS, &slots) || !cores || !slots)
      return false;
   unsigned words = vp_image_registers(&cso->normal);
   if (!words || !gpu->warp_size || !threads || !gpu->granule ||
       gpu->granule % gpu->warp_size)
      return false;

   unsigned warps = DIV_ROUND_UP(threads, gpu->warp_size);
   unsigned unit = gpu->granule / gpu->warp_size;
   unsigned capacity = gpu->words / gpu->partitions / gpu->granule;
   unsigned resident = (capacity / DIV_ROUND_UP(words, unit)) * gpu->partitions / warps;
   if (!resident)
      return false;
   if ((resident + 1) * warps <= slots) {
      unsigned peak = DIV_ROUND_UP((resident + 1) * warps, gpu->partitions);
      cso->budget = (capacity / peak) * unit;
      cso->resident_grid = cores * resident;
   }
   return true;
}

/* Keep a distinct link address for each image. Alternating dispatches can
 * reuse both modules without replacing code under a resident kernel. */
static bool
vp_compile_image(struct vp_screen *screen, const struct vp_compiler_target *target,
                 const char *ir, struct vp_compute_image *image)
{
   simple_mtx_lock(&screen->resident_lock);
   bool ok = vp_compile_vxbin(target, ir, screen->next_program_address, false,
                              &image->data, &image->size);
   if (ok) {
      uint64_t image_end;
      memcpy(&image_end, (const char *)image->data + 8, sizeof(image_end));
      screen->next_program_address = ALIGN_POT(image_end, 4096);
   }
   simple_mtx_unlock(&screen->resident_lock);
   return ok;
}

static struct vp_compute_image *
vp_select_image(struct vp_screen *screen, struct vp_cso *cso, const uint32_t grid[3])
{
   /* A grid that already fits has no waiting group to hide spill traffic.
    * Compare without multiplying three potentially large dimensions. */
   if (!cso->budget || (uint64_t)grid[0] * grid[1] <= cso->resident_grid / grid[2])
      return &cso->normal;

   if (!cso->compact.data) {
      struct vp_compiler_target target = screen->target;
      target.max_words = cso->budget;
      if (!vp_compile_image(screen, &target, cso->ir, &cso->compact))
         return NULL;
      vp_free_ir(cso->ir);
      cso->ir = NULL;
      unsigned words = vp_image_registers(&cso->compact);
      if (!words)
         return NULL;
      /* Account for the packaged image, not just allocator intent.
       * Decline a larger upload or a variant with no residency gain. */
      if (words > cso->budget || cso->compact.size > cso->normal.size) {
         cso->budget = 0;
         vp_release_image(&cso->compact);
         cso->compact = (struct vp_compute_image){0};
         return &cso->normal;
      }
   }
   return &cso->compact;
}

static void *create_compute_state(struct pipe_context *pipe,
                                  const struct pipe_compute_state *state)
{
   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;
   nir_shader *nir = vp_screen_take_dev_nir(pipe->screen, (nir_shader *)state->prog);
   if (!nir)
      nir = nir_shader_clone(NULL, (nir_shader *)state->prog);
   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size) {
      nir->info.shared_size = ALIGN(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size, 16);
   }
   cso->lmem_size = nir->info.shared_size;
   vp_dbg("vortexpipe: compile %p: %s", (void *)cso,
          nir->info.name ? nir->info.name : "compute");
   vp_scan_descriptors(nir, cso->descs, &cso->num_descs);
   char *ir = NULL;
   struct vp_screen *screen = vp_reg_get(pipe->screen);
   bool ok = vp_nir_to_llvm(&screen->target, nir, &ir, NULL, NULL, 1, 0);
   cso->scratch_size = nir->scratch_size;
   if (ok)
      ok = vp_compile_image(screen, &screen->target, ir, &cso->normal);
   if (ok && screen->target.partitions && screen->target.xlen == 32 &&
       !cso->lmem_size && getenv("HACKRTCORE_RAYGEN_THREADS") &&
       strstr(ir, "\"vortex-rt-pipeline\"")) {
      ok = vp_raygen_budget(cso, screen, nir->info.workgroup_size[0]);
      if (ok && cso->budget) {
         cso->ir = ir;
         ir = NULL;
      }
   }
   vp_free_ir(ir);
   ralloc_free(nir);
   if (!ok) {
      vp_release_image(&cso->normal);
      free(cso);
      return NULL;
   }
   return cso;
}

static void bind_compute_state(struct pipe_context *pipe, void *state)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   ctx->cur_cso = state;
}

static void delete_compute_state(struct pipe_context *pipe, void *state)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   struct vp_cso *cso = state;
   if (!cso)
      return;
   if (ctx->cur_cso == cso)
      ctx->cur_cso = NULL;
   vp_free_ir(cso->ir);
   vp_release_image(&cso->normal);
   vp_release_image(&cso->compact);
   free(cso);
}

static void set_constant_buffer(struct pipe_context *pipe, enum pipe_shader_type shader,
                                unsigned index, bool ownership,
                                const struct pipe_constant_buffer *cb)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   if (shader == PIPE_SHADER_COMPUTE) {
      pipe_resource_reference(&ctx->cbuf[index].buffer, cb ? cb->buffer : NULL);
      ctx->cbuf[index].buffer_offset = cb ? cb->buffer_offset : 0;
      ctx->cbuf[index].buffer_size = cb ? cb->buffer_size : 0;
      ctx->cbuf[index].user_buffer = cb ? cb->user_buffer : NULL;
   }
   ctx->lp_set_constant_buffer(pipe, shader, index, ownership, cb);
}

static void set_shader_buffers(struct pipe_context *pipe, enum pipe_shader_type shader,
                               unsigned start, unsigned count,
                               const struct pipe_shader_buffer *buffers, unsigned writable)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   if (shader == PIPE_SHADER_COMPUTE) {
      for (unsigned i = 0; i < count; ++i) {
         struct pipe_shader_buffer *dst = &ctx->sbuf[start + i];
         const struct pipe_shader_buffer *src = buffers ? &buffers[i] : NULL;
         pipe_resource_reference(&dst->buffer, src ? src->buffer : NULL);
         dst->buffer_offset = src ? src->buffer_offset : 0;
         dst->buffer_size = src ? src->buffer_size : 0;
      }
   }
   ctx->lp_set_shader_buffers(pipe, shader, start, count, buffers, writable);
}

/* DCR bit 0 starts a new instruction fetch epoch after transfer. Bit 1
 * consumes the first raygen in that epoch, possibly after compute work. */
enum {
   VP_FETCH_AFTER_TRANSFER = 1u,
   VP_FIRST_RAYGEN = 2u,
};

static void launch_grid(struct pipe_context *pipe, const struct pipe_grid_info *info)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   struct vp_screen *screen = vp_reg_get(pipe->screen);
   struct vp_cso *cso = ctx->cur_cso;
   if (!cso) {
      mesa_loge("vortexpipe: dispatch has no compiled compute shader");
      abort();
   }
   uint32_t grid[3];
   memcpy(grid, info->grid, sizeof(grid));
   if (info->indirect)
      pipe_buffer_read(pipe, info->indirect, info->indirect_offset, sizeof(grid), grid);
   if (!grid[0] || !grid[1] || !grid[2])
      return;
   struct vp_compute_image *image = vp_select_image(screen, cso, grid);
   if (!image) {
      mesa_loge("vortexpipe: raygen image compilation failed");
      abort();
   }
   const uint8_t pending = ctx->transfer_pending &
      (VP_FETCH_AFTER_TRANSFER | (info->raygen ? VP_FIRST_RAYGEN : 0u));
   if (pending) {
      if (vx_dcr_write(ctx->dev, VX_DCR_BASE_CACHE_FLUSH, pending) != 0)
         abort();
      ctx->transfer_pending &= ~pending;
   }
   struct pipe_transfer *maps[VP_MAX_CBUFS] = { 0 };
   struct vp_const_buffer cbufs[VP_MAX_CBUFS] = { 0 };
   for (unsigned i = 0; i < VP_MAX_CBUFS; i++) {
      const struct pipe_constant_buffer *cb = &ctx->cbuf[i];
      if (!cb->buffer_size)
         continue;
      const void *host = cb->user_buffer;
      if (cb->buffer)
         host = pipe_buffer_map(pipe, cb->buffer, PIPE_MAP_READ, &maps[i]);
      cbufs[i].host = (const char *)host + cb->buffer_offset;
      cbufs[i].size = cb->buffer_size;
   }
   struct pipe_transfer *smap[VP_MAX_SSBO] = { 0 };
   struct vp_ssbo ssbos[VP_MAX_SSBO];
   unsigned count = 0;
   for (unsigned i = 0; i < VP_MAX_SSBO; ++i) {
      const struct pipe_shader_buffer *buffer = &ctx->sbuf[i];
      if (!buffer->buffer || !buffer->buffer_size)
         continue;
      const char *host = pipe_buffer_map(pipe, buffer->buffer, PIPE_MAP_READ, &smap[i]);
      ssbos[count++] = (struct vp_ssbo) {
         .host = host + buffer->buffer_offset,
         .size = buffer->buffer_size,
         .slot = i,
#ifdef VP_HACKRTCORE
         .trace_cmd = info->raygen && i == 0,
#endif
      };
   }
   vp_screen_resident_dirty_all(pipe->screen);
   vp_dbg("vortexpipe: dispatch %u shader=%p grid=%u,%u,%u block=%u,%u,%u shared=%u",
          ctx->launches, (void *)cso, grid[0], grid[1], grid[2],
          info->block[0], info->block[1], info->block[2], cso->lmem_size);
   if (info->variable_private_mem > UINT32_MAX - cso->scratch_size) {
      mesa_loge("vortexpipe: private thread storage size overflow");
      abort();
   }
   bool ok = vp_launch(pipe->screen, ctx->dev, image->data, image->size,
                       &image->module, &image->kernel,
                       cbufs, cso->descs, cso->num_descs,
                       ssbos, count, grid, info->block, info->grid_base,
                       cso->lmem_size,
                       cso->scratch_size + info->variable_private_mem,
                       vp_image_registers(image), screen->has_rtu);
   for (unsigned i = 0; i < VP_MAX_CBUFS; i++)
      if (maps[i])
         pipe_buffer_unmap(pipe, maps[i]);
   for (unsigned i = 0; i < VP_MAX_SSBO; ++i)
      if (smap[i])
         pipe_buffer_unmap(pipe, smap[i]);
   if (!ok) {
      mesa_loge("vortexpipe: compute dispatch failed");
      abort();
   }
   ctx->launches++;
   vp_dbg("vortexpipe: completed dispatch %u", ctx->launches);
}

static void copy_region(struct pipe_context *pipe, struct pipe_resource *dst,
                        unsigned level, unsigned x, unsigned y, unsigned z,
                        struct pipe_resource *src, unsigned src_level,
                        const struct pipe_box *box)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   ctx->lp_resource_copy_region(pipe, dst, level, x, y, z, src, src_level, box);
   ctx->transfer_pending = VP_FETCH_AFTER_TRANSFER | VP_FIRST_RAYGEN;
}

static void clear_buffer(struct pipe_context *pipe, struct pipe_resource *res,
                         unsigned offset, unsigned size, const void *value, int value_size)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   ctx->lp_clear_buffer(pipe, res, offset, size, value, value_size);
   ctx->transfer_pending = VP_FETCH_AFTER_TRANSFER | VP_FIRST_RAYGEN;
}

static uint64_t create_texture_handle(struct pipe_context *pipe,
                                      struct pipe_sampler_view *view,
                                      const struct pipe_sampler_state *sampler)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   uint64_t value = ctx->lp_create_texture_handle(pipe, view, sampler);
   struct lp_texture_handle *handle = (void *)(uintptr_t)value;
   if (handle && handle->functions) {
      _mesa_hash_table_insert(ctx->texture_functions, handle->functions, handle->functions);
      vp_reg_put(handle->functions, handle->functions);
   }
   return value;
}

static void destroy_context(struct pipe_context *pipe)
{
   struct vp_context *ctx = vp_reg_get(pipe);
   for (unsigned i = 0; i < PIPE_MAX_CONSTANT_BUFFERS; i++)
      pipe_resource_reference(&ctx->cbuf[i].buffer, NULL);
   for (unsigned i = 0; i < PIPE_MAX_SHADER_BUFFERS; ++i)
      pipe_resource_reference(&ctx->sbuf[i].buffer, NULL);
   vp_dbg("vortexpipe: device dispatches=%u", ctx->launches);
   hash_table_foreach(ctx->texture_functions, entry)
      vp_reg_del(entry->key);
   _mesa_hash_table_destroy(ctx->texture_functions, NULL);
   ctx->lp_context_destroy(pipe);
   vp_reg_del(pipe);
   free(ctx);
}

struct pipe_context *vp_context_create(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct vp_screen *vps = vp_reg_get(screen);
   struct pipe_context *pipe = vps->lp_context_create(screen, priv, flags);
   if (!pipe)
      return NULL;
   struct vp_context *ctx = CALLOC_STRUCT(vp_context);
   if (!ctx) {
      pipe->destroy(pipe);
      return NULL;
   }
   ctx->texture_functions = _mesa_pointer_hash_table_create(NULL);
   if (!ctx->texture_functions) {
      free(ctx);
      pipe->destroy(pipe);
      return NULL;
   }
   ctx->lp_create_texture_handle = pipe->create_texture_handle;
   pipe->create_texture_handle = create_texture_handle;
   ctx->dev = vps->dev;
   ctx->lp_resource_copy_region = pipe->resource_copy_region;
   ctx->lp_clear_buffer = pipe->clear_buffer;
   pipe->resource_copy_region = copy_region;
   pipe->clear_buffer = clear_buffer;
   ctx->lp_set_constant_buffer = pipe->set_constant_buffer;
   ctx->lp_set_shader_buffers = pipe->set_shader_buffers;
   ctx->lp_context_destroy = pipe->destroy;
   vp_reg_put(pipe, ctx);
   pipe->create_compute_state = create_compute_state;
   pipe->bind_compute_state = bind_compute_state;
   pipe->delete_compute_state = delete_compute_state;
   pipe->set_constant_buffer = set_constant_buffer;
   pipe->set_shader_buffers = set_shader_buffers;
   pipe->launch_grid = launch_grid;
   pipe->destroy = destroy_context;
   return pipe;
}
