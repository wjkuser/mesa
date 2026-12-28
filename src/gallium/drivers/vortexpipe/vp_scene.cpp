/* SPDX-License-Identifier: MIT */
#include "vp_scene.h"
#include "../../frontends/lavapipe/lvp_bvh.h"
#include <hackrtcore/bvh.h>
#include <hackrtcore/scene_layout.h>
#include <hackrtcore/scene_builder.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

extern "C" unsigned
vp_instance_blas_stride(void)
{
   const char *step = std::getenv("HACKRTCORE_BVH_INSTANCE_BLAS_STRIDE_BYTES");
   if (step && !std::strcmp(step, "8")) return 8;
   if (step && !std::strcmp(step, "64")) return 64;
   std::fputs("Missing or invalid instance BLAS pointer stride\n", stderr);
   std::abort();
}

namespace {
using namespace vortex::rtu;

// Test the union of transformed BLAS root children before fetching the
// instance descriptor. All occupied slots refer to one leaf, even if a ray
// intersects several children. The ordinary instance bound remains in its
// parent, so every point is still subject to the original conservative test.
static std::vector<uint8_t>
instance_union(const BvhLayout &layout, const std::vector<uint8_t> &root,
               const float otw[12], const float low[3], const float high[3],
               double limit)
{
   if (root.empty() || limit == 0)
      return {};
   if (root.size() != layout.node_bytes || root.size() < sizeof(VxBvhWideHeader) + layout.width * 8)
      throw std::invalid_argument("invalid root record size");
   VxBvhWideHeader src;
   memcpy(&src, root.data(), sizeof(src));
   const unsigned count = src.reserved[0];
   if (count < 2)
      return {};
   if (count > layout.width)
      throw std::runtime_error("invalid child count in instance BLAS root");

   struct Box { float lo[3], hi[3]; };
   // Select using unpadded dimensions. The rounding guard belongs to the
   // stored endpoints, and must not shift an inclusive area threshold.
   const auto surface = [otw](const float *lo, const float *hi) {
      double extent[3]{};
      for (unsigned a = 0; a < 3; ++a)
         for (unsigned b = 0; b < 3; ++b)
            extent[a] += std::abs(double(otw[4*a+b])) * (double(hi[b]) - lo[b]);
      return extent[0]*extent[1] + extent[1]*extent[2] + extent[2]*extent[0];
   };
   const double budget = limit * surface(low, high);
   if (!(budget > 0))
      return {};
   Box cover{};
   std::vector<Box> boxes(count);
   double total = 0;
   for (unsigned i = 0; i < count; ++i) {
      const auto *slot = root.data() + sizeof(src) + 8 * i;
      float lo[3], hi[3];
      for (unsigned a = 0; a < 3; ++a) {
         const double scale = std::ldexp(1., int(src.exponent[a]) - int(layout.exponent_bias));
         lo[a] = float(double(src.origin[a]) + scale * slot[2*a]);
         hi[a] = float(double(src.origin[a]) + scale * (slot[2*a+1] + layout.upper_increment));
         if (!(lo[a] <= hi[a]) || !std::isfinite(lo[a]) || !std::isfinite(hi[a]))
            throw std::runtime_error("invalid quantized BLAS root child");
      }
      total += surface(lo, hi);
      if (total > budget)
         return {};
      Box &b = boxes[i];
      vortex::raytrace::instance_bounds(otw, lo, hi, b.lo, b.hi);
      for (unsigned a = 0; a < 3; ++a) {
         cover.lo[a] = i ? std::min(cover.lo[a], b.lo[a]) : b.lo[a];
         cover.hi[a] = i ? std::max(cover.hi[a], b.hi[a]) : b.hi[a];
      }
   }

   VxBvhWideHeader dst{};
   dst.type = kVxBvhMultiBoxInstance;
   std::vector<uint8_t> record(layout.node_bytes);
   for (unsigned a = 0; a < 3; ++a) {
      dst.origin[a] = cover.lo[a];
      const double extent = double(cover.hi[a]) - cover.lo[a];
      int shift = -int(layout.exponent_bias);
      if (extent > 0) {
         const double mantissa = std::frexp(extent / (255 + layout.upper_increment), &shift);
         if (mantissa == .5) --shift;
         shift = std::max(shift, -int(layout.exponent_bias));
         if (shift + int(layout.exponent_bias) > 255)
            throw std::overflow_error("instance root exceeds the quantized node range");
      }
      dst.exponent[a] = uint8_t(shift + int(layout.exponent_bias));
      for (unsigned i = 0; i < count; ++i) {
         auto *slot = record.data() + sizeof(dst) + 8 * i;
         const auto &b = boxes[i];
         const int q = int(std::floor(std::ldexp(double(b.lo[a]) - cover.lo[a], -shift)));
         const int r = int(std::ceil(std::ldexp(double(b.hi[a]) - cover.lo[a], -shift)));
         slot[2*a] = uint8_t(std::min(q, 255));
         slot[2*a+1] = uint8_t(std::max(int(slot[2*a]), r - int(layout.upper_increment)));
         slot[6] = 0xff;
         slot[7] = i ? 0 : 0x40;
      }
   }
   memcpy(record.data(), &dst, sizeof(dst));
   for (size_t at = sizeof(dst) + 8 * count; at + 8 <= record.size(); at += 8)
      record[at] = 0xff;
   return record;
}

static double
instance_area_limit()
{
   const char *text = std::getenv("HACKRTCORE_BVH_INSTANCE_AREA_RATIO");
   if (!text || !*text)
      throw std::invalid_argument("missing instance area limit");
   std::istringstream input(text);
   input.imbue(std::locale::classic());
   double limit;
   if (!(input >> limit) || !input.eof() || !(limit >= 0 && limit <= 1))
      throw std::invalid_argument("invalid instance area limit");
   return limit;
}

class Scene {
public:
   explicit Scene(vp_as_ctx *ctx) : ctx(ctx) {}
   vp_as_ctx *ctx;
   struct Blas {
      uint32_t address, size;
      std::vector<uint8_t> root;
   };
   std::unordered_map<const void *, Blas> blases;
   BvhLayout layout = BvhLayout::from_environment();
   std::vector<uint8_t> bytes = std::vector<uint8_t>(RTU_BVH_SCENE_HDR_BYTES);
   struct Instance {
      // The pipeline ABI also exposes the two transforms as consecutive matrices.
      std::array<uint8_t, RTU_INSTANCE_METADATA_BYTES> matrices_and_state{};
      uint64_t blas = 0;
      uint32_t custom = 0;
   };
   std::vector<Instance> instances;
   std::unordered_map<unsigned, std::vector<uint8_t>> unions;
   const double area_limit = instance_area_limit();

   void write_instance_fields()
   {
      if (instances.empty()) return;
      const size_t stride = vp_instance_blas_stride();
      const bool grouped = stride == sizeof(uint64_t);
      const size_t group = RTU_INSTANCE_GROUP_COUNT;
      const size_t n = instances.size();
      const size_t length = grouped ? ((n + group - 1) / group) * RTU_INSTANCE_GROUP_BYTES : n * stride;
      if (length > RTU_BVH_MAX_SCENE_BYTES - RTU_AS_METADATA_OFFSET)
         throw std::runtime_error("instance metadata exceeds scene address space");
      bytes.resize(RTU_AS_METADATA_OFFSET + length, 0);
      auto *table = bytes.data() + RTU_AS_METADATA_OFFSET;
      for (size_t i = 0; i < n; ++i) {
         auto *base = table + (grouped ? i / group * RTU_INSTANCE_GROUP_BYTES : i * stride);
         const auto &entry = instances[i];
         const auto slot = i % group;
         memcpy(base + (grouped ? RTU_INSTANCE_GROUP_BLAS + slot * stride : 0), &entry.blas, 8);
         memcpy(base + (grouped ? RTU_INSTANCE_GROUP_CUSTOM + slot * stride : 8), &entry.custom, 4);
         memcpy(base + (grouped ? RTU_INSTANCE_GROUP_OTW + slot * 48 : 16),
                entry.matrices_and_state.data(), 48);
      }
   }

   const Blas &relocate_blas(const void *source)
   {
      auto found = blases.find(source);
      if (found != blases.end())
         return found->second;
      Scene child(ctx);
      child.bytes.clear();
      blake3_hash key;
      uint32_t size = 0;
      uint64_t address = 0;
      auto primitives = child.collect_primitives(source);
      const bool cacheable = child.static_fast_trace;
      // Copy only the packed root while the residency lock protects it. A
      // reused BLAS and a freshly built one must yield identical TLAS boxes.
      std::vector<uint8_t> root(static_fast_trace && area_limit > 0 ? layout.node_bytes : 0);
      if (cacheable) {
         child.blas_key(primitives, key);
         address = vp_as_cached_blas(ctx, source, key, &size, root.data(), root.size());
      }
      if (!address) {
         if (child.build(primitives) != 0)
            throw std::runtime_error("BLAS root must start its allocation");
         size = child.bytes.size();
         if (!root.empty() && root.size() <= size)
            memcpy(root.data(), child.bytes.data(), root.size());
         auto *copy = static_cast<uint8_t *>(malloc(size));
         if (!copy) throw std::bad_alloc();
         memcpy(copy, child.bytes.data(), size);
         address = vp_as_resident_address(ctx, source, copy, size, cacheable ? key : nullptr);
      }
      if (!address || address > UINT32_MAX)
         throw std::runtime_error("could not allocate addressable BLAS storage");
      if (size < root.size())
         throw std::runtime_error("incomplete BLAS root");
      return blases.emplace(source, Blas{uint32_t(address), size, std::move(root)}).first->second;
   }

   template<typename T> uint32_t append(const T &value)
   {
      uint32_t offset = bytes.size();
      const auto *data = reinterpret_cast<const uint8_t *>(&value);
      bytes.insert(bytes.end(), data, data + sizeof(value));
      return offset;
   }

   using Primitives = std::vector<vortex::raytrace::BvhPrimitive>;
   bool static_fast_trace = false;

   // Hash the decoded static BLAS inputs, never host pointers, allocator
   // padding or unused bytes in a Vulkan allocation. Stable sorting consumes
   // the input order. The TLAS always resolves its current child addresses.
   void blas_key(const Primitives &primitives, blake3_hash key) const
   {
      struct mesa_blake3 hash;
      _mesa_blake3_init(&hash);
      _mesa_blake3_update(&hash, &layout, sizeof(layout));
      for (const auto &p : primitives) {
         _mesa_blake3_update(&hash, p.mn, sizeof(p.mn));
         _mesa_blake3_update(&hash, p.mx, sizeof(p.mx));
         _mesa_blake3_update(&hash, &p.no_duplicate_any_hit, sizeof(p.no_duplicate_any_hit));
         const size_t size = p.payload.size();
         _mesa_blake3_update(&hash, &size, sizeof(size));
         _mesa_blake3_update(&hash, p.payload.data(), size);
      }
      _mesa_blake3_final(&hash, key);
   }

   Primitives collect_primitives(const void *base)
   {
      Primitives primitives;
      const auto flags = static_cast<const lvp_bvh_header *>(base)->build_flags;
      static_fast_trace = (flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) &&
                          !(flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
      collect(static_cast<const uint8_t *>(base), LVP_BVH_ROOT_NODE, primitives, static_fast_trace);
      return primitives;
   }

   uint32_t build(Primitives &primitives)
   {
      std::stable_sort(primitives.begin(), primitives.end(), [](const auto &a, const auto &b) {
         VxBvhLeafHeader ah, bh;
         memcpy(&ah, a.payload.data(), sizeof(ah));
         memcpy(&bh, b.payload.data(), sizeof(bh));
         return std::pair(ah.geometry_index, ah.prim_base) < std::pair(bh.geometry_index, bh.prim_base);
      });
      write_instance_fields();
      vortex::raytrace::InstanceBoundsRecords records;
      if (primitives.size() > 1 && !unions.empty()) {
         records.resize(primitives.size());
         for (size_t i = 0; i < primitives.size(); ++i) {
            VxBvhLeafHeader h;
            memcpy(&h, primitives[i].payload.data(), sizeof(h));
            const auto it = unions.find(h.prim_base);
            if (it != unions.end())
               records[i] = std::move(it->second);
         }
      }
      uint32_t root = vortex::raytrace::append_bvh(primitives, layout, bytes, records, static_fast_trace);
      if (root == UINT32_MAX)
         throw std::runtime_error("RTU BVH exceeds leaf address range");
      return root;
   }

   void collect(const uint8_t *base, uint32_t id,
                std::vector<vortex::raytrace::BvhPrimitive> &primitives, bool static_fast_trace)
   {
      if (id == LVP_BVH_INVALID_NODE)
         return;
      if ((id & 7u) == lvp_bvh_node_internal) {
         const auto &box = *reinterpret_cast<const lvp_bvh_box_node *>(base + (id & ~7u));
         collect(base, box.children[0], primitives, static_fast_trace);
         collect(base, box.children[1], primitives, static_fast_trace);
         return;
      }
      const uint32_t offset = node(base, id);
      vortex::raytrace::BvhPrimitive primitive{};
      primitive.payload.assign(bytes.begin() + offset, bytes.end());
      bytes.resize(offset);
      const void *source = base + (id & ~7u);
      if ((id & 7u) == lvp_bvh_node_triangle) {
         const auto &tri = *static_cast<const lvp_bvh_triangle_node *>(source);
         primitive.no_duplicate_any_hit = (tri.geometry_id_and_flags & LVP_GEOMETRY_NO_DUPLICATE_ANY_HIT) != 0;
         for (unsigned a = 0; a < 3; ++a) {
            primitive.mn[a] = std::min({tri.coords[0][a], tri.coords[1][a], tri.coords[2][a]});
            primitive.mx[a] = std::max({tri.coords[0][a], tri.coords[1][a], tri.coords[2][a]});
         }
      } else if ((id & 7u) == lvp_bvh_node_aabb) {
         const auto &box = static_cast<const lvp_bvh_aabb_node *>(source)->bounds;
         memcpy(primitive.mn, &box.min, sizeof(primitive.mn));
         memcpy(primitive.mx, &box.max, sizeof(primitive.mx));
      } else {
         const auto &instance = *static_cast<const lvp_bvh_instance_node *>(source);
         const auto &box = reinterpret_cast<const lvp_bvh_header *>(instance.bvh_ptr)->bounds;
         float transform[12], low[3], high[3];
         memcpy(transform, instance.otw_matrix.values, sizeof(transform));
         memcpy(low, &box.min, sizeof(low));
         memcpy(high, &box.max, sizeof(high));
         if (low[0] > high[0] || low[1] > high[1] || low[2] > high[2]) {
            // Keep the Vulkan ID and metadata from node(). Static trace builds
            // omit the reference. In an editable tree it occupies its origin.
            if (static_fast_trace)
               return;
            for (unsigned a = 0; a < 3; ++a)
               primitive.mn[a] = primitive.mx[a] = transform[4 * a + 3];
         } else {
            vortex::raytrace::instance_bounds(transform, low, high, primitive.mn, primitive.mx);
            if (static_fast_trace && area_limit > 0) {
               const auto &blas = blases.at(reinterpret_cast<const void *>(instance.bvh_ptr));
               auto record = instance_union(layout, blas.root, transform, low, high, area_limit);
               if (!record.empty())
                  unions.emplace(instance.instance_id, std::move(record));
            }
         }
      }
      primitives.push_back(std::move(primitive));
   }

   uint32_t node(const uint8_t *base, uint32_t id)
   {
      const void *source = base + (id & ~7u);
      switch (id & 7u) {
      case lvp_bvh_node_triangle: {
         const auto &src = *static_cast<const lvp_bvh_triangle_node *>(source);
         uint32_t opaque = (src.geometry_id_and_flags & LVP_GEOMETRY_OPAQUE) ? 1 : 0;
         bytes.resize((bytes.size() + 15) & ~size_t(15), 0);
         uint32_t offset = append(VxBvhLeafHeader{
            RTU_BVH_KIND_LEAF_TRI | (1u << RTU_BVH_COUNT_SHIFT),
            src.geometry_id_and_flags & 0x0fffffffu, opaque, src.primitive_id});
         VxBvhTri triangle{};
         memcpy(triangle.v0, src.coords[0], sizeof(triangle.v0));
         memcpy(triangle.v1, src.coords[1], sizeof(triangle.v1));
         memcpy(triangle.v2, src.coords[2], sizeof(triangle.v2));
         triangle.flags = opaque;
         triangle.primitive_id = src.primitive_id;
         append(triangle);
         return offset;
      }
      case lvp_bvh_node_aabb: {
         const auto &src = *static_cast<const lvp_bvh_aabb_node *>(source);
         bytes.resize((bytes.size() + 15) & ~size_t(15), 0);
         const uint32_t geometry = src.geometry_id_and_flags & RTU_BVH_RECORD_GEOMETRY_MASK;
         const bool opaque = src.geometry_id_and_flags & LVP_GEOMETRY_OPAQUE;
         const bool unique = src.geometry_id_and_flags & LVP_GEOMETRY_NO_DUPLICATE_ANY_HIT;
         uint32_t offset = append(VxBvhLeafHeader{
            RTU_BVH_KIND_LEAF_PROC | (1u << RTU_BVH_COUNT_SHIFT),
            geometry, opaque ? RTU_BVH_FLAG_OPAQUE : 0u, src.primitive_id});
         append(rtu_bvh_primitive_record{
            src.primitive_id, geometry | (opaque ? RTU_BVH_RECORD_OPAQUE : 0u) |
                              (unique ? RTU_BVH_RECORD_NO_DUPLICATE : 0u)});
         return offset;
      }
      case lvp_bvh_node_instance: {
         const auto &src = *static_cast<const lvp_bvh_instance_node *>(source);
         VxBvhInstance instance{};
         const auto &blas = relocate_blas(reinterpret_cast<const void *>(src.bvh_ptr));
         instance.blas_root_byte_offset = blas.address;
         memcpy(instance.xform, src.otw_matrix.values, sizeof(instance.xform));
         instance.instance_id = blas.size;
         uint32_t flags = src.sbt_offset_and_flags;
         uint32_t native_flags =
            ((flags & LVP_INSTANCE_TRIANGLE_FACING_CULL_DISABLE) ? RTU_INST_FLAG_TRI_CULL_DIS : 0) |
            ((flags & LVP_INSTANCE_TRIANGLE_FLIP_FACING) ? RTU_INST_FLAG_TRI_FLIP : 0) |
            ((flags & LVP_INSTANCE_FORCE_OPAQUE) ? RTU_INST_FLAG_FORCE_OPAQUE : 0) |
            ((flags & LVP_INSTANCE_NO_FORCE_NOT_OPAQUE) ? 0 : RTU_INST_FLAG_FORCE_NO_OPQ);
         instance.cull_mask = (src.custom_instance_and_mask >> 24) |
                              (native_flags << RTU_INST_FLAGS_SHIFT);
         if (instances.size() <= src.instance_id)
            instances.resize(src.instance_id + 1);
         auto &entry = instances[src.instance_id];
         entry.blas = blas.address;
         entry.custom = src.custom_instance_and_mask & 0xffffffu;
         auto &metadata = entry.matrices_and_state;
         memcpy(metadata.data(), src.otw_matrix.values, 48);
         memcpy(metadata.data() + 48, src.wto_matrix.values, 48);
         uint32_t sbt_offset = flags & 0xffffffu;
         instance.sbt_offset = sbt_offset;
         bytes.resize((bytes.size() + 15) & ~size_t(15), 0);
         if (layout.width <= kVxBvhCompactInstanceSlots && (blas.address & 15u) == 0) {
            VxBvhCompactInstance record{};
            record.blas_address_and_flags = blas.address | native_flags;
            record.blas_bytes = blas.size;
            record.instance_id = src.instance_id;
            record.sbt_offset_and_mask = sbt_offset | (src.custom_instance_and_mask & 0xff000000u);
            memcpy(record.world_to_object, src.wto_matrix.values, sizeof(record.world_to_object));
            uint32_t offset = append(VxBvhLeafHeader{
               RTU_BVH_KIND_LEAF_INST | (1u << RTU_BVH_COUNT_SHIFT), 0,
               RTU_BVH_INSTANCE_EXTERNAL_BLAS | RTU_BVH_INSTANCE_COMPACT_RECORD, src.instance_id});
            append(record);
            return offset;
         }
         uint32_t offset = append(VxBvhLeafHeader{
            RTU_BVH_KIND_LEAF_INST | (1u << RTU_BVH_COUNT_SHIFT), 0, RTU_BVH_INSTANCE_EXTERNAL_BLAS, src.instance_id});
         append(instance);
         return offset;
      }
      }
      std::abort();
   }


};
}

extern "C" uint8_t *
vp_build_scene(vp_as_ctx *ctx, const void *acceleration_structure, uint32_t *size)
try {
   Scene scene(ctx);
   auto primitives = scene.collect_primitives(acceleration_structure);
   uint32_t root = scene.build(primitives);
   uint32_t table = scene.bytes.size();
   for (const auto &instance : scene.instances)
      scene.append(instance.matrices_and_state);
   uint32_t header[] = {root, RTU_SCENE_KIND_BVH_WIDE, uint32_t(scene.bytes.size()), table};
   memcpy(scene.bytes.data(), header, sizeof(header));
   *size = scene.bytes.size();
   auto *result = static_cast<uint8_t *>(malloc(*size));
   if (result)
      memcpy(result, scene.bytes.data(), *size);
   return result;
} catch (const std::exception &) {
   return nullptr;
}
