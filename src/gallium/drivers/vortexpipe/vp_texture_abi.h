/* SPDX-License-Identifier: MIT */
#ifndef VP_TEXTURE_ABI_H
#define VP_TEXTURE_ABI_H
#include <stdint.h>

#define VP_TEXTURE_LEVELS 16
enum vp_texture_format {
   VP_TEXTURE_RGBA8_UNORM = 1,
   VP_TEXTURE_BGRA8_UNORM,
   VP_TEXTURE_RGBA8_SRGB,
   VP_TEXTURE_BGRA8_SRGB,
   VP_TEXTURE_RGBA32_FLOAT,
   VP_TEXTURE_R32_FLOAT,
};
enum vp_texture_wrap {
   VP_TEXTURE_REPEAT,
   VP_TEXTURE_MIRROR_REPEAT,
   VP_TEXTURE_CLAMP_EDGE,
   VP_TEXTURE_CLAMP_BORDER,
};
enum vp_texture_filter { VP_TEXTURE_NEAREST, VP_TEXTURE_LINEAR };
enum vp_texture_mip_filter {
   VP_TEXTURE_MIP_NONE,
   VP_TEXTURE_MIP_NEAREST,
   VP_TEXTURE_MIP_LINEAR,
};

/* The image and sampler headers occupy 32 bytes each. A pitched view
 * shares storage with the linear image path and supplies explicit mip data. */
struct vp_texture_descriptor {
   uint64_t base;
   uint32_t width, height;
   uint32_t format, swizzle;
   uint8_t first_level, last_level, pitched;
};
struct vp_sampler_descriptor {
   uint8_t wrap_s, wrap_t;
   uint8_t min_filter:1, mag_filter:1, mip_filter:2, normalized_coords:1;
   float min_lod, max_lod, lod_bias, border_color[4];
};
struct vp_texture_pitches {
   uint32_t row_stride[VP_TEXTURE_LEVELS];
   uint32_t mip_offset[VP_TEXTURE_LEVELS];
};
struct vp_sampled_descriptor {
   struct vp_texture_descriptor texture;
   struct vp_sampler_descriptor sampler;
   struct vp_texture_pitches pitches;
};

/* Byte coordinates within a 64-byte by 8-row group interleave x and y.
 * Consecutive 16-byte runs from four rows share one aligned 64-byte line. */
struct vp_texture_level {
   uint64_t offset, size;
   uint32_t columns, rows;
};

static inline struct vp_texture_level
vp_texture_level_layout(const struct vp_texture_descriptor *image,
                        unsigned level, unsigned pixel_bytes)
{
   uint32_t rows = 8;
   while (rows < 128 && (uint64_t)image->height * 3 > rows * 4)
      rows *= 2;
   struct vp_texture_level tile = {0, 0, 0, 0};
   for (unsigned l = 0; l <= level; l++) {
      uint32_t w = image->width >> l, h = image->height >> l;
      if (!w) w = 1;
      if (!h) h = 1;
      while (rows > 8 && h <= rows / 2)
         rows /= 2;
      tile.offset += tile.size;
      tile.columns = (uint32_t)(((uint64_t)w * pixel_bytes + 63) / 64);
      tile.rows = rows;
      tile.size = (uint64_t)tile.columns * 64 * rows * (((uint64_t)h + rows - 1) / rows);
   }
   return tile;
}

static inline uint64_t
vp_texture_byte_offset(const struct vp_texture_level *tile, uint32_t x, uint32_t y)
{
   uint64_t group = (uint64_t)(y / tile->rows) * tile->columns + x / 64;
   uint32_t within = (y % tile->rows / 8) * 512 + ((x & 32) << 3) +
                     ((y & 4) << 5) + ((x & 16) << 2) + ((y & 3) << 4) + (x & 15);
   return tile->offset + group * tile->rows * 64 + within;
}
#endif
