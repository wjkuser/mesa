/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vp_nir_to_llvm.h"
#include "nir_builder.h"
#include "util/hash_table.h"
#include "registers.h"
#include "scene_layout.h"
#include "vp_scene.h"

/* Per-query shader state. Arrays retain the application's array dimensions. */
enum query_word {
   Q_SCENE, Q_FLAGS, Q_MASK, Q_ORIGIN, Q_DIRECTION = Q_ORIGIN + 3,
   Q_MIN = Q_DIRECTION + 3, Q_HANDLE, Q_PHASE, Q_ACTION,
   Q_RANGE_ADDRESS, Q_RANGE_COUNT, Q_RANGE_CURSOR, Q_RETURN_FLAGS, Q_CONTROL, Q_TRAVERSAL, Q_CURSOR,
   Q_CANDIDATE = 32, Q_COMMITTED = Q_CANDIDATE + VX_RT_SLOT_COUNT,
   Q_WORDS = Q_COMMITTED + VX_RT_SLOT_COUNT,
};
static_assert(Q_CURSOR + VX_RT_CURSOR_WORDS <= Q_CANDIDATE, "overlapping query state");

enum query_phase { Q_INITIALIZED, Q_HAS_CANDIDATE, Q_COMPLETE };

static const struct glsl_type *
state_type(const struct glsl_type *type, unsigned words)
{
   if (glsl_type_is_array(type))
      return glsl_array_type(state_type(glsl_get_array_element(type), words),
                             glsl_get_length(type), 0);
   return glsl_array_type(glsl_uint_type(), words, 0);
}

static nir_deref_instr *
state_deref(nir_builder *b, nir_deref_instr *query, nir_variable *state)
{
   if (query->deref_type == nir_deref_type_var)
      return nir_build_deref_var(b, state);
   assert(query->deref_type == nir_deref_type_array);
   return nir_build_deref_array(b,
      state_deref(b, nir_deref_instr_parent(query), state), query->arr.index.ssa);
}

static nir_def *
load(nir_builder *b, nir_deref_instr *state, unsigned word)
{
   return nir_load_deref(b, nir_build_deref_array_imm(b, state, word));
}

static void
store(nir_builder *b, nir_deref_instr *state, unsigned word, nir_def *value)
{
   for (unsigned c = 0; c < value->num_components; ++c)
      nir_store_deref(b, nir_build_deref_array_imm(b, state, word + c),
                      nir_channel(b, value, c), 1);
}

static nir_def *
load_vector(nir_builder *b, nir_deref_instr *state, unsigned word, unsigned count)
{
   nir_def *v[4];
   for (unsigned c = 0; c < count; ++c)
      v[c] = load(b, state, word + c);
   return nir_vec(b, v, count);
}

static const unsigned hit_slots[] = {
   VX_RT_OBJECT_RAY_ORIGIN, VX_RT_OBJECT_RAY_ORIGIN + 1, VX_RT_OBJECT_RAY_ORIGIN + 2,
   VX_RT_OBJECT_RAY_DIRECTION, VX_RT_OBJECT_RAY_DIRECTION + 1, VX_RT_OBJECT_RAY_DIRECTION + 2,
   VX_RT_HIT_T, VX_RT_HIT_BARY_U, VX_RT_HIT_BARY_V, VX_RT_HIT_ATTR_0,
   VX_RT_HIT_PRIMITIVE_ID, VX_RT_HIT_INSTANCE_ID, VX_RT_HIT_GEOMETRY_INDEX,
   VX_RT_HIT_INSTANCE_CUSTOM, VX_RT_HIT_FLAGS,
};

enum instance_field { INSTANCE_BLAS, INSTANCE_CUSTOM, INSTANCE_OTW };

static nir_def *
instance_field_address(nir_builder *b, nir_deref_instr *state, nir_def *id,
                       enum instance_field field)
{
   nir_def *base = nir_iadd_imm(b, load(b, state, Q_SCENE), RTU_AS_METADATA_OFFSET);
   unsigned stride = vp_instance_blas_stride();
   if (stride == 8) {
      nir_def *group = nir_udiv_imm(b, id, RTU_INSTANCE_GROUP_COUNT);
      nir_def *slot = nir_umod_imm(b, id, RTU_INSTANCE_GROUP_COUNT);
      unsigned offset = field == INSTANCE_BLAS ? RTU_INSTANCE_GROUP_BLAS :
                        field == INSTANCE_OTW ? RTU_INSTANCE_GROUP_OTW : RTU_INSTANCE_GROUP_CUSTOM;
      base = nir_iadd(b, base, nir_imul_imm(b, group, RTU_INSTANCE_GROUP_BYTES));
      return nir_iadd(b, nir_iadd_imm(b, base, offset),
                      nir_imul_imm(b, slot, field == INSTANCE_OTW ? 48 : stride));
   }
   unsigned offset = field == INSTANCE_BLAS ? 0 : field == INSTANCE_CUSTOM ? 8 : 16;
   return nir_iadd(b, nir_iadd_imm(b, base, offset), nir_imul_imm(b, id, stride));
}

/* Both triangle selectors consume the same reference. Resolve the instance
 * and BLAS once, and keep both loads inside the indirect branch. */
static void
decode_ids(nir_builder *b, nir_deref_instr *state, unsigned bank, nir_def *procedural)
{
   nir_def *ref = load(b, state, bank + VX_RT_HIT_PRIMITIVE_ID);
   nir_def *geometry = load(b, state, bank + VX_RT_HIT_GEOMETRY_INDEX);
   nir_push_if(b, nir_inot(b, procedural));
   nir_def *tag = nir_ushr_imm(b, ref, VX_RT_PRIMITIVE_TAG_SHIFT);
   /* Compact arithmetic precedes the skip over the dependent table reads.
    * The extended index is scaled by the reference format. */
   nir_def *extended = nir_uge_imm(b, tag, VX_RT_PRIMITIVE_INDIRECT);
   nir_def *shift = nir_ishl_imm(b, tag, 2);
   nir_def *mask = nir_iadd_imm(b, nir_ushr(b, nir_imm_int(b, 0x10000000), shift), -1);
   nir_def *local = nir_iand(b, ref, mask);
   nir_def *width = nir_isub(b, nir_imm_int(b, 28), shift);
   nir_def *geom = nir_ushr(b, nir_iand_imm(b, ref, 0x0fffffff), width);
   nir_push_if(b, extended);
   nir_def *instance = load(b, state, bank + VX_RT_HIT_INSTANCE_ID);
   nir_def *ptr = instance_field_address(b, state, instance, INSTANCE_BLAS);
   nir_def *blas = nir_load_global_constant(b, nir_u2u64(b, ptr), 8, 1, 64);
   nir_def *ordinal = nir_ishl(b, nir_iand_imm(b, ref, 0x1fffffff),
                              nir_iadd_imm(b, tag, -(int)VX_RT_PRIMITIVE_INDIRECT));
   nir_def *offset = nir_imul_imm(b, nir_u2u64(b, ordinal), sizeof(struct rtu_bvh_primitive_record));
   nir_def *address = nir_iadd(b, nir_iadd_imm(b, blas, RTU_AS_METADATA_OFFSET), offset);
   nir_def *ids = nir_load_global_constant(b, address, 8, 2, 32);
   nir_def *indirect_id = nir_channel(b, ids, 0);
   nir_def *indirect_geom = nir_iand_imm(b, nir_channel(b, ids, 1), RTU_BVH_RECORD_GEOMETRY_MASK);
   nir_pop_if(b, NULL);
   nir_def *tri_id = nir_if_phi(b, indirect_id, local);
   nir_def *tri_geom = nir_if_phi(b, indirect_geom, geom);
   nir_pop_if(b, NULL);
   nir_def *id = nir_if_phi(b, tri_id, ref);
   nir_def *index = nir_if_phi(b, tri_geom, geometry);
   store(b, state, bank + VX_RT_HIT_PRIMITIVE_ID, id);
   store(b, state, bank + VX_RT_HIT_GEOMETRY_INDEX, index);
}

static void
snapshot(nir_builder *b, nir_deref_instr *state, unsigned bank,
         nir_def *token, bool committed_registers, nir_def *distance, nir_def *record)
{
   /* For triangle intersections the event word already holds barycentric V.
    * AABB and generated intersections have no Vulkan barycentric attributes.
    * A separate committed bank belongs to an earlier event, so read that
    * bank's own distance and V when the caller supplies no event payload. */
   nir_def *flags = committed_registers
      ? nir_vortex_rt_get_committed(b, 32, token, .base = VX_RT_HIT_FLAGS)
      : nir_vortex_rt_get(b, 32, token, .base = VX_RT_HIT_FLAGS);
   /* A missing committed hit has no attributes to decode. Preserve the
    * previous distance bound (initially rayTMax) for generateIntersection,
    * and refresh the validity flag even when the returned record is empty. */
   if (committed_registers) {
      store(b, state, bank + VX_RT_HIT_FLAGS, flags);
      nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, flags, VX_RT_HIT_VALID), 0));
   }
   nir_def *is_procedural = bank == Q_CANDIDATE
      ? (record ? nir_ilt_imm(b, record, 0) : nir_ieq_imm(b, token, VX_RT_EVENT_AABB))
      : nir_ine_imm(b, nir_iand_imm(b, flags, VX_RT_HIT_PROCEDURAL), 0);
   for (unsigned i = 0; i < ARRAY_SIZE(hit_slots); ++i) {
      unsigned slot = hit_slots[i];
      if (committed_registers && slot == VX_RT_HIT_FLAGS) continue;
      nir_def *value = slot == VX_RT_HIT_T && distance ? distance :
         slot == VX_RT_HIT_BARY_V && record ? record :
         slot == VX_RT_HIT_FLAGS ? flags : committed_registers
         ? nir_vortex_rt_get_committed(b, 32, token, .base = slot)
         : nir_vortex_rt_get(b, 32, token, .base = slot);
      if (slot == VX_RT_HIT_T) value = nir_iand_imm(b, value, 0x7fffffff);
      store(b, state, bank + slot, value);
   }
   decode_ids(b, state, bank, is_procedural);
   if (committed_registers) nir_pop_if(b, NULL);
}

static void
commit_candidate(nir_builder *b, nir_deref_instr *state)
{
   for (unsigned i = 0; i < ARRAY_SIZE(hit_slots); ++i)
      store(b, state, Q_COMMITTED + hit_slots[i],
            load(b, state, Q_CANDIDATE + hit_slots[i]));
}

/* Inline traversal uses separate action fields for opaque and alpha
 * geometry. The first command disables both primitive classes and the
 * second selects the classes enabled by the application. Keep the public
 * flags intact for rayQueryGetRayFlagsEXT. */
static nir_def *
query_control(nir_builder *b, nir_def *dir, nir_def *flags)
{
   nir_def *opaque = nir_ior(b, nir_iand_imm(b, flags, VX_RT_FLAG_NO_OPAQUE),
      nir_ushr_imm(b, nir_iand_imm(b, flags, VX_RT_FLAG_CULL_OPAQUE), 6));
   nir_def *alpha = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, flags, VX_RT_FLAG_OPAQUE), 1),
      nir_ushr_imm(b, nir_iand_imm(b, flags, VX_RT_FLAG_CULL_NO_OPAQUE), 7));
   nir_def *control = nir_ior(b, opaque, nir_ishl_imm(b, alpha, VX_RT_QUERY_ALPHA_SHIFT));
   nir_def *skip_tri = nir_ine_imm(b, nir_iand_imm(b, flags, VX_RT_FLAG_SKIP_TRIANGLES), 0);
   nir_def *skip_box = nir_ine_imm(b, nir_iand_imm(b, flags, VX_RT_FLAG_SKIP_AABBS), 0);
   control = nir_ior(b, control, nir_bcsel(b, skip_tri,
                     nir_imm_int(b, VX_RT_QUERY_TRIANGLE_MASK), nir_imm_int(b, 0)));
   control = nir_ior(b, control, nir_bcsel(b, skip_box,
                     nir_imm_int(b, VX_RT_QUERY_AABB_MASK), nir_imm_int(b, 0)));

   /* A zero direction submits an empty command. A constant nonzero
    * component folds away the selection. */
   nir_push_if(b, nir_feq_imm(b, nir_channel(b, dir, 0), 0.0f));
   nir_push_if(b, nir_feq_imm(b, nir_channel(b, dir, 1), 0.0f));
   nir_def *empty = nir_feq_imm(b, nir_channel(b, dir, 2), 0.0f);
   nir_def *result = nir_bcsel(b, empty, nir_imm_int(b, VX_RT_QUERY_EMPTY), control);
   nir_pop_if(b, NULL);
   result = nir_if_phi(b, result, control);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, result, control);
}

static void
initialize(nir_builder *b, nir_intrinsic_instr *in, nir_deref_instr *state, unsigned return_flags)
{
   store(b, state, Q_SCENE, nir_u2u32(b, in->src[1].ssa));
   /* The packet and the shader's local leaf loop must agree even for
    * dynamically computed public ray flags. Pass the group only through
    * the metadata recovered from the pipeline's constant OR operand. */
   store(b, state, Q_FLAGS, nir_iand_imm(b, in->src[2].ssa, ~VX_RT_FLAG_EXTRA_LEAVES_MASK));
   store(b, state, Q_RETURN_FLAGS, nir_imm_int(b, return_flags));
   store(b, state, Q_MASK, in->src[3].ssa);
   nir_def *dir = in->src[6].ssa;
   if (!(return_flags & VX_RT_FLAG_TRACE_PIPELINE)) {
      /* Inline queries form their control fields in the dynamic scope of
       * initialize. The command and the ray use the same direction. */
      nir_def *inputs = nir_vortex_rt_query_inputs(b, in->src[2].ssa, dir);
      dir = nir_channels(b, inputs, 0xe);
      nir_def *flags = nir_channel(b, inputs, 0);
      store(b, state, Q_CONTROL, query_control(b, dir, flags));
      /* CP_WRITE 0x000 consumes face culling and termination in its
       * low control word. Opacity actions occupy the adjoining word. */
      nir_def *stop = nir_ishl_imm(b, nir_iand_imm(b, flags, VX_RT_FLAG_TERMINATE_ON_FIRST_HIT), 5);
      store(b, state, Q_TRAVERSAL,
            nir_ior(b, nir_iand_imm(b, flags, VX_RT_QUERY_FACE_MASK), stop));
   }
   store(b, state, Q_ORIGIN, in->src[4].ssa);
   store(b, state, Q_MIN, in->src[5].ssa);
   store(b, state, Q_DIRECTION, dir);
   /* Native RayQuery skips the descriptor load and SM-to-RT submission
    * for a runtime visibility mask with no enabled instance bits. */
   nir_def *empty = nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, in->src[3].ssa, 255), 0),
                              nir_ieq_imm(b, in->src[1].ssa, 0));
   store(b, state, Q_PHASE, nir_bcsel(b, empty, nir_imm_int(b, Q_COMPLETE),
                                      nir_imm_int(b, Q_INITIALIZED)));
   store(b, state, Q_ACTION, nir_imm_int(b, VX_RT_ACTION_START));
   if (!(return_flags & VX_RT_FLAG_TRACE_PIPELINE)) {
      for (unsigned i = 0; i < VX_RT_CURSOR_WORDS; ++i)
         store(b, state, Q_CURSOR + i, nir_imm_int(b, 0));
   }
   store(b, state, Q_RANGE_COUNT, nir_imm_int(b, 0));
   store(b, state, Q_RANGE_CURSOR, nir_imm_int(b, 0));
   /* A new traversal discards both records of the previous ray. Only
    * the type and initial upper bound exist until a new hit is returned.
    * Describe the lifetime before promoting the per-query array to SSA. */
   store(b, state, Q_RANGE_ADDRESS, nir_undef(b, 1, 32));
   for (unsigned i = 0; i < ARRAY_SIZE(hit_slots); ++i) {
      unsigned slot = hit_slots[i];
      if (slot == VX_RT_HIT_FLAGS)
         continue;
      store(b, state, Q_CANDIDATE + slot, nir_undef(b, 1, 32));
      if (slot != VX_RT_HIT_T)
         store(b, state, Q_COMMITTED + slot, nir_undef(b, 1, 32));
   }
   store(b, state, Q_CANDIDATE + VX_RT_HIT_FLAGS, nir_imm_int(b, 0));
   store(b, state, Q_COMMITTED + VX_RT_HIT_FLAGS, nir_imm_int(b, 0));
   store(b, state, Q_COMMITTED + VX_RT_HIT_T, in->src[7].ssa);
}

/* A procedural leaf returns the address and length of its AABB record list;
 * each proceed consumes the next ID. */
static void
load_range(nir_builder *b, nir_deref_instr *state)
{
   store(b, state, Q_RANGE_ADDRESS, load(b, state, Q_CANDIDATE + VX_RT_LEAF_PRIMITIVES));
   store(b, state, Q_RANGE_COUNT, load(b, state, Q_CANDIDATE + VX_RT_LEAF_PRIMITIVE_COUNT));
   store(b, state, Q_RANGE_CURSOR, nir_imm_int(b, 0));
}

static nir_def *
range_pending(nir_builder *b, nir_deref_instr *state)
{
   return nir_ult(b, load(b, state, Q_RANGE_CURSOR), load(b, state, Q_RANGE_COUNT));
}

static void
select_primitive(nir_builder *b, nir_deref_instr *state, bool inline_query)
{
   nir_def *address = nir_iadd(b, load(b, state, Q_RANGE_ADDRESS),
      nir_imul_imm(b, load(b, state, Q_RANGE_CURSOR), sizeof(struct rtu_bvh_primitive_record)));
   /* A TraceRay callback receives a primitive-list reference. A generated
    * hit returns the same reference to the accepted record. Only a shader
    * consuming PrimitiveId needs the word behind it. */
   store(b, state, Q_CANDIDATE + VX_RT_HIT_PRIMITIVE_ID, inline_query
      ? nir_load_global_constant(b, nir_u2u64(b, address), 4, 1, 32) : address);
   store(b, state, Q_RANGE_CURSOR, nir_iadd_imm(b, load(b, state, Q_RANGE_CURSOR), 1));
}

/* A local procedural return is ordered near to far within one parent and
 * one instance. A generated hit can discard the unvisited suffix, unlike
 * a set of candidates already dispatched for intersection by the RT unit. */
static void
next_leaf(nir_builder *b, nir_deref_instr *state, nir_def *context)
{
   nir_def *flags = load(b, state, Q_CANDIDATE + VX_RT_HIT_FLAGS);
   nir_def *more = nir_ine_imm(b, nir_iand_imm(b, flags, VX_RT_HIT_MORE_LEAVES), 0);
   nir_push_if(b, nir_iand(b, more, nir_inot(b, range_pending(b, state))));
   nir_def *key = nir_ior(b, context, nir_ushr_imm(b,
      nir_iand_imm(b, flags, VX_RT_LEAF_ORDINAL_MASK), VX_RT_LEAF_ORDINAL_SHIFT));
   nir_def *near = nir_vortex_rt_get_committed(b, 32, key, .base = VX_RT_LEAF_NEAR);
   nir_push_if(b, nir_fge(b, load(b, state, Q_COMMITTED + VX_RT_HIT_T), near));
   nir_def *meta = nir_vortex_rt_get_committed(b, 32, key, .base = VX_RT_LEAF_META);
   store(b, state, Q_RANGE_ADDRESS,
         nir_vortex_rt_get_committed(b, 32, key, .base = VX_RT_LEAF_LIST));
   store(b, state, Q_RANGE_COUNT, nir_iand_imm(b, meta, VX_RT_LEAF_COUNT_MASK));
   store(b, state, Q_RANGE_CURSOR, nir_imm_int(b, 0));
   store(b, state, Q_CANDIDATE + VX_RT_HIT_GEOMETRY_INDEX,
         nir_vortex_rt_get_committed(b, 32, key, .base = VX_RT_LEAF_GEOMETRY));
   store(b, state, Q_CANDIDATE + VX_RT_HIT_FLAGS, nir_ushr_imm(b, meta, VX_RT_LEAF_FLAGS_SHIFT));
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

static nir_def *instance_record(nir_builder *b, nir_deref_instr *state, unsigned bank);

/* Whether the RT unit evaluates opacity micromaps (Ada and later). Without it,
 * as on Ampere, the driver checks for an attached micromap in SM code at every
 * triangle candidate and at completion: a dependent load of the instance
 * record and of its flags, then a flag test. The native 3090 RayQuery SASS has
 * this path; the 4060 SASS has none. An attached micromap makes the hit
 * non-opaque. The scene builders attach none. */
static bool
omm_engine(void)
{
   const char *value = getenv("HACKRTCORE_RTU_OMM_ENGINE");
   if (!value || (strcmp(value, "0") && strcmp(value, "1"))) {
      fprintf(stderr, "vortexpipe: HACKRTCORE_RTU_OMM_ENGINE requires a public target profile\n");
      abort();
   }
   return strcmp(value, "0") != 0;
}

static void
check_micromap(nir_builder *b, nir_deref_instr *state, unsigned bank)
{
   if (omm_engine())
      return;
   nir_def *flags = nir_load_global_constant(b, nir_u2u64(b, nir_iadd_imm(b,
      instance_record(b, state, bank), RTU_INSTANCE_METADATA_FLAGS_OFFSET)), 4, 1, 32);
   nir_def *attached = nir_ine_imm(b, nir_iand_imm(b, flags, RTU_INSTANCE_FLAG_OPACITY_MICROMAP), 0);
   nir_def *hit = load(b, state, bank + VX_RT_HIT_FLAGS);
   store(b, state, bank + VX_RT_HIT_FLAGS,
         nir_bcsel(b, attached, nir_iand_imm(b, hit, ~VX_RT_HIT_OPAQUE), hit));
}

static void
snapshot_terminal(nir_builder *b, nir_deref_instr *state, nir_def *status, nir_def *distance, nir_def *record)
{
   /* Completion and a committed hit are different results. Native query
    * lowering classifies the returned record before decoding hit attributes;
    * a miss has no instance record for the software micromap check either. */
   nir_push_if(b, nir_ieq_imm(b, status, VX_RT_STS_DONE_HIT));
   snapshot(b, state, Q_COMMITTED, status, false, distance, record);
   /* A reported procedural intersection has no triangle opacity map. */
   if (!omm_engine()) {
      nir_def *flags = load(b, state, Q_COMMITTED + VX_RT_HIT_FLAGS);
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, flags, VX_RT_HIT_PROCEDURAL), 0));
      check_micromap(b, state, Q_COMMITTED);
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   store(b, state, Q_COMMITTED + VX_RT_HIT_FLAGS, nir_imm_int(b, 0));
   nir_pop_if(b, NULL);
}

#ifdef VP_HACKRTCORE
/* Inline CP_READ supplies a triangle or procedural record before the
 * traversal cursor. A triangle's signed distance distinguishes a candidate
 * from an accepted intersection. The empty record leaves the shader's
 * previous hit (including a generated intersection) and tMax intact. */
static void
inline_response(nir_builder *b, nir_deref_instr *state, nir_def *aabb,
                nir_def *distance, nir_def *record)
{
   nir_push_if(b, aabb);
   snapshot(b, state, Q_CANDIDATE, record, false, distance, record);
   load_range(b, state);
   select_primitive(b, state, true);
   nir_push_else(b, NULL);
   nir_push_if(b, nir_ige_imm(b, record, 0));
   snapshot(b, state, Q_CANDIDATE, record, false, distance, record);
   check_micromap(b, state, Q_CANDIDATE);
   nir_push_if(b, nir_ige_imm(b, distance, 0));
   commit_candidate(b, state);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);

   /* Preserve all three cursor vectors before returning to application
    * code, which can issue a second independent query. */
   for (unsigned i = 0; i < VX_RT_CURSOR_WORDS; ++i) {
      nir_def *word = i < VX_RT_CURSOR_PRIMARY
         ? nir_vortex_rt_get(b, 32, record, .base = i)
         : nir_vortex_rt_get_committed(b, 32, record,
              .base = VX_RT_CURSOR_TAIL + i - VX_RT_CURSOR_PRIMARY);
      store(b, state, Q_CURSOR + i, word);
   }
   nir_push_if(b, nir_ine_imm(b, load(b, state, Q_CURSOR + VX_RT_CURSOR_SCENE_BYTES), 0));
   snapshot(b, state, Q_COMMITTED, record, true, NULL, NULL);
   store(b, state, Q_PHASE, nir_imm_int(b, Q_HAS_CANDIDATE));
   store(b, state, Q_ACTION, nir_imm_int(b, VX_RT_ACTION_IGNORE));
   nir_push_else(b, NULL);
   store(b, state, Q_PHASE, nir_imm_int(b, Q_COMPLETE));
   nir_pop_if(b, NULL);
   nir_vortex_rt_wait(b, 32, load(b, state, Q_HANDLE));
}
#endif


static nir_def *
proceed(nir_builder *b, nir_deref_instr *state, nir_def *continuation, unsigned mode)
{
   const unsigned extra = (mode & VX_RT_FLAG_EXTRA_LEAVES_MASK) >> VX_RT_FLAG_EXTRA_LEAVES_SHIFT;
   const bool inline_query = !(mode & VX_RT_FLAG_TRACE_PIPELINE);
   nir_push_if(b, nir_ine_imm(b, load(b, state, Q_PHASE), Q_COMPLETE));
   nir_def *generated = nir_ieq_imm(b, load(b, state, Q_ACTION), VX_RT_ACTION_GENERATE);
   nir_push_if(b, nir_iand(b, generated, nir_ine_imm(b, nir_iand_imm(b,
      load(b, state, Q_FLAGS), VX_RT_FLAG_TERMINATE_ON_FIRST_HIT), 0)));
   store(b, state, Q_PHASE, nir_imm_int(b, Q_COMPLETE));
   nir_push_else(b, NULL);
   if (extra) next_leaf(b, state, continuation);
   nir_push_if(b, range_pending(b, state));
   select_primitive(b, state, inline_query);
   nir_push_else(b, NULL);
   /* Native RayQuery and TraceRay both return traversal state to SM at a
    * candidate. Resume submits the ray and that state as a new RT request.
    * Only a generated hit returns its accepted primitive. */
   nir_push_if(b, generated);
   nir_vortex_rt_set(b, load(b, state, Q_COMMITTED + VX_RT_HIT_PRIMITIVE_ID),
                     .base = VX_RT_HIT_PRIMITIVE_ID);
   nir_pop_if(b, NULL);
   nir_vortex_rt_set(b, continuation, .base = VX_RT_QUERY_CONTEXT);
   nir_def *action = load(b, state, Q_ACTION);
   if (extra) {
      nir_def *ordinal = nir_iand_imm(b, load(b, state, Q_COMMITTED + VX_RT_HIT_FLAGS),
                                     VX_RT_LEAF_ORDINAL_MASK);
      action = nir_bcsel(b, generated, nir_ior(b, action, ordinal), action);
   }
   nir_vortex_rt_set(b, action, .base = VX_RT_QUERY_ACTION);
   nir_def *request_flags = load(b, state, Q_FLAGS);
   if (inline_query)
      request_flags = nir_iand_imm(b, request_flags,
         ~(VX_RT_FLAG_OPAQUE | VX_RT_FLAG_NO_OPAQUE | VX_RT_FLAG_CULL_OPAQUE |
           VX_RT_FLAG_CULL_NO_OPAQUE | VX_RT_FLAG_SKIP_TRIANGLES | VX_RT_FLAG_SKIP_AABBS |
           VX_RT_QUERY_FACE_MASK | VX_RT_FLAG_TERMINATE_ON_FIRST_HIT));
   nir_def *flags = nir_ior(b, nir_ior(b, request_flags, load(b, state, Q_RETURN_FLAGS)),
       nir_ishl_imm(b, nir_iand_imm(b, load(b, state, Q_MASK), 255), 16));
   /* A new traversal consumes the AS root descriptor. A resumed traversal
    * already owns its root/extent in the returned continuation and must not
    * reload the AS header on every candidate round trip. Keep this selection
    * in shader control flow, before issuing the request. */
   nir_push_if(b, nir_ieq_imm(b, load(b, state, Q_ACTION), VX_RT_ACTION_START));
   nir_def *scene = nir_u2u64(b, load(b, state, Q_SCENE));
   nir_def *root = nir_load_global_constant(b, scene, 4, 1, 32);
   nir_def *format = nir_load_global_constant(b, nir_iadd_imm(b, scene, 4), 4, 1, 32);
   nir_def *bytes = nir_load_global_constant(b, nir_iadd_imm(b, scene, 8), 4, 1, 32);
   /* CP submission consumes an absolute root address, formed by SM code. */
   nir_def *descriptor = nir_vec2(b,
      nir_ior(b, nir_iadd(b, load(b, state, Q_SCENE), root), format), bytes);
   nir_push_else(b, NULL);
   nir_def *unused_descriptor = nir_imm_ivec2(b, 0, 0);
   nir_pop_if(b, NULL);
   descriptor = nir_if_phi(b, descriptor, unused_descriptor);
   /* Inline queries stage three vector fields under the same predicate.
    * Their registers are prepared before the issue group on both paths.
    * A fresh ray selects 0x200, a resume selects 0x100/0x180/0x190. */
   if (inline_query) {
      for (unsigned i = 0; i < VX_RT_CURSOR_WORDS; ++i)
         nir_vortex_rt_set(b, load(b, state, Q_CURSOR + i), .base = i);
      nir_def *control = load(b, state, Q_CONTROL);
      nir_vortex_rt_set(b, load(b, state, Q_TRAVERSAL), .base = VX_RT_QUERY_TRAVERSAL);
      nir_vortex_rt_set(b, nir_ior_imm(b, control, VX_RT_QUERY_TRIANGLE_MASK | VX_RT_QUERY_AABB_MASK),
                        .base = VX_RT_QUERY_OPACITY);
      nir_vortex_rt_set(b, control, .base = VX_RT_QUERY_PRIMITIVES);
   }
   /* CP_WRITE 0x50 takes the original upper bound for a new ray and
    * the accepted distance on resume. This word is shared by both paths. */
   store(b, state, Q_HANDLE, nir_vortex_rt_wtrace_prepared(b, 32,
       load(b, state, Q_SCENE), flags, load_vector(b, state, Q_ORIGIN, 3),
       load_vector(b, state, Q_DIRECTION, 3),
       load(b, state, Q_MIN), load(b, state, Q_COMMITTED + VX_RT_HIT_T), descriptor));

   nir_def *token = nir_vortex_rt_event_wait(b, 32, load(b, state, Q_HANDLE));
   nir_def *distance = NULL, *record = NULL;
#ifdef VP_HACKRTCORE
   /* Native CP_READ 0x300 word 3 carries triangle V or the procedural
    * type/count. EVENT_WAIT exposes that word in our ISA. Word 1 carries
    * signed distance for triangle hits. Keep both for this event. */
   record = token;
   distance = nir_vortex_rt_get(b, 32, record, .base = VX_RT_HIT_T);
   nir_def *procedural = nir_iand(b,
      nir_ieq_imm(b, nir_iand_imm(b, record, VX_RT_RESULT_TYPE_MASK), VX_RT_RESULT_PROCEDURAL),
      nir_ine_imm(b, nir_iand_imm(b, record, VX_RT_RESULT_COUNT_MASK), 0));
   /* An opaque triangle either shortens the traversal or completes it.
    * Only a procedural hit can return a candidate to this TraceRay. */
   nir_def *triangle = mode & VX_RT_FLAG_OPAQUE ? nir_imm_false(b)
      : nir_ilt_imm(b, nir_iand(b, nir_inot(b, record), distance), 0);
   token = nir_bcsel(b, procedural, nir_imm_int(b, VX_RT_EVENT_AABB),
      nir_bcsel(b, triangle, nir_imm_int(b, VX_RT_EVENT_TRIANGLE),
                nir_imm_int(b, VX_RT_EVENT_COMPLETE)));
   if (inline_query) {
      inline_response(b, state, procedural, distance, record);
   } else
#endif
   {
      nir_def *complete = nir_ieq_imm(b, token, VX_RT_EVENT_COMPLETE);
      nir_push_if(b, complete);
      nir_def *terminal = nir_vortex_rt_wait(b, 32, load(b, state, Q_HANDLE));
      snapshot_terminal(b, state, terminal, distance, record);
      store(b, state, Q_PHASE, nir_imm_int(b, Q_COMPLETE));
      nir_push_else(b, NULL);
      snapshot(b, state, Q_CANDIDATE, token, false, distance, record);
      if (inline_query) {
         snapshot(b, state, Q_COMMITTED, token, true, NULL, NULL);
      } else {
         /* A TraceRay callback observes the running upper bound. The
          * previous winner's IDs and attributes stay in the continuation.
          * On completion the terminal record supplies them, or a locally
          * accepted candidate replaces them before early termination. */
         nir_def *prior = nir_vortex_rt_get_committed(b, 32, token, .base = VX_RT_HIT_FLAGS);
         nir_push_if(b, nir_test_mask(b, prior, VX_RT_HIT_VALID));
         nir_def *bound = nir_vortex_rt_get_committed(b, 32, token, .base = VX_RT_HIT_T);
         store(b, state, Q_COMMITTED + VX_RT_HIT_T, nir_iand_imm(b, bound, 0x7fffffff));
         nir_pop_if(b, NULL);
      }
      nir_push_if(b, nir_ieq_imm(b, token, VX_RT_EVENT_TRIANGLE));
      check_micromap(b, state, Q_CANDIDATE);
      nir_pop_if(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, token, VX_RT_EVENT_AABB));
      load_range(b, state);
      select_primitive(b, state, inline_query);
      nir_pop_if(b, NULL);
      nir_vortex_rt_wait(b, 32, load(b, state, Q_HANDLE));
      store(b, state, Q_PHASE, nir_imm_int(b, Q_HAS_CANDIDATE));
      store(b, state, Q_ACTION, nir_imm_int(b, VX_RT_ACTION_IGNORE));
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   return nir_ieq_imm(b, load(b, state, Q_PHASE), Q_HAS_CANDIDATE);
}

static void
terminate(nir_builder *b, nir_deref_instr *state)
{
   store(b, state, Q_PHASE, nir_imm_int(b, Q_COMPLETE));
}

static nir_def *
instance_record(nir_builder *b, nir_deref_instr *state, unsigned bank)
{
   nir_def *scene = load(b, state, Q_SCENE);
   nir_def *table = nir_load_global_constant(b,
      nir_u2u64(b, nir_iadd_imm(b, scene, RTU_SCENE_INSTANCE_TABLE_OFFSET)), 4, 1, 32);
   return nir_iadd(b, nir_iadd(b, scene, table), nir_imul_imm(b,
      load(b, state, bank + VX_RT_HIT_INSTANCE_ID), RTU_INSTANCE_METADATA_BYTES));
}

static nir_def *
query_value(nir_builder *b, nir_intrinsic_instr *in, nir_deref_instr *state, unsigned mode)
{
   bool committed = nir_intrinsic_committed(in);
   unsigned bank = committed ? Q_COMMITTED : Q_CANDIDATE;
   nir_def *hit_flags = load(b, state, bank + VX_RT_HIT_FLAGS);
   switch (nir_intrinsic_ray_query_value(in)) {
   case nir_ray_query_value_intersection_type: {
      nir_def *procedural = nir_ine_imm(b, nir_iand_imm(b, hit_flags, VX_RT_HIT_PROCEDURAL), 0);
      if (!committed)
         return mode & VX_RT_FLAG_OPAQUE ? nir_imm_int(b, 1) : nir_b2i32(b, procedural);
      return nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, hit_flags, VX_RT_HIT_VALID), 0),
                      nir_bcsel(b, procedural, nir_imm_int(b, 2), nir_imm_int(b, 1)),
                      nir_imm_int(b, 0));
   }
   case nir_ray_query_value_intersection_t: return load(b, state, bank + VX_RT_HIT_T);
   case nir_ray_query_value_intersection_barycentrics:
      return load_vector(b, state, bank + VX_RT_HIT_BARY_U, 2);
   case nir_ray_query_value_intersection_primitive_index: {
      nir_def *reference = load(b, state, bank + VX_RT_HIT_PRIMITIVE_ID);
      if (!(mode & VX_RT_FLAG_TRACE_PIPELINE))
         return reference;
      if (!committed && (mode & VX_RT_FLAG_OPAQUE))
         return nir_load_global_constant(b, nir_u2u64(b, reference), 4, 1, 32);
      nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, hit_flags, VX_RT_HIT_PROCEDURAL), 0));
      nir_def *id = nir_load_global_constant(b, nir_u2u64(b, reference), 4, 1, 32);
      nir_pop_if(b, NULL);
      return nir_if_phi(b, id, reference);
   }
   case nir_ray_query_value_intersection_geometry_index:
      return load(b, state, bank + VX_RT_HIT_GEOMETRY_INDEX);
   case nir_ray_query_value_intersection_instance_id:
      return load(b, state, bank + VX_RT_HIT_INSTANCE_ID);
   case nir_ray_query_value_intersection_instance_custom_index: {
      nir_def *value = load(b, state, bank + VX_RT_HIT_INSTANCE_CUSTOM);
      nir_push_if(b, nir_ieq_imm(b, value, RTU_INSTANCE_CUSTOM_FROM_TABLE));
      nir_def *address = instance_field_address(b, state,
         load(b, state, bank + VX_RT_HIT_INSTANCE_ID), INSTANCE_CUSTOM);
      nir_def *custom = nir_load_global_constant(b, nir_u2u64(b, address), 4, 1, 32);
      nir_pop_if(b, NULL);
      return nir_if_phi(b, custom, value);
   }
   case nir_ray_query_value_intersection_front_face:
      return nir_ieq_imm(b, load(b, state, bank + VX_RT_HIT_ATTR_0), 0xfe);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      if (mode & VX_RT_FLAG_OPAQUE) return nir_imm_true(b);
      return nir_ine_imm(b, nir_iand_imm(b, hit_flags, VX_RT_HIT_OPAQUE), 0);
   case nir_ray_query_value_intersection_object_ray_origin:
      return load_vector(b, state, bank + VX_RT_OBJECT_RAY_ORIGIN, 3);
   case nir_ray_query_value_intersection_object_ray_direction:
      return load_vector(b, state, bank + VX_RT_OBJECT_RAY_DIRECTION, 3);
   case nir_ray_query_value_world_ray_origin: return load_vector(b, state, Q_ORIGIN, 3);
   case nir_ray_query_value_world_ray_direction: return load_vector(b, state, Q_DIRECTION, 3);
   case nir_ray_query_value_flags: return load(b, state, Q_FLAGS);
   case nir_ray_query_value_tmin: return load(b, state, Q_MIN);
   case nir_ray_query_value_intersection_instance_sbt_index:
      return nir_load_global_constant(b, nir_u2u64(b, nir_iadd_imm(b,
         instance_record(b, state, bank), RTU_INSTANCE_METADATA_SBT_OFFSET)), 4, 1, 32);
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object: {
      unsigned offset = nir_intrinsic_column(in) * 4;
      nir_def *base, *rows[3];
      if (nir_intrinsic_ray_query_value(in) == nir_ray_query_value_intersection_world_to_object)
         base = nir_iadd_imm(b, instance_record(b, state, bank), 48);
      else
         base = instance_field_address(b, state,
            load(b, state, bank + VX_RT_HIT_INSTANCE_ID), INSTANCE_OTW);
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_load_global_constant(b, nir_u2u64(b,
            nir_iadd_imm(b, base, offset + r * 16)), 4, 1, 32);
      return nir_vec3(b, rows[0], rows[1], rows[2]);
   }
   default: unreachable("unsupported ray query value");
   }
}

static unsigned
continuation_size(const struct glsl_type *type)
{
   return glsl_type_is_array(type)
      ? glsl_get_length(type) * continuation_size(glsl_get_array_element(type))
      : VX_RT_QUERY_CONTEXT_BYTES + VX_RT_QUERY_SPILL_BYTES;
}

static nir_def *
continuation_address(nir_builder *b, nir_deref_instr *query, unsigned base)
{
   if (query->deref_type == nir_deref_type_var)
      return nir_iadd_imm(b, nir_load_scratch_base_ptr(b, 1, 32), base);
   return nir_iadd(b, continuation_address(b, nir_deref_instr_parent(query), base),
      nir_imul_imm(b, query->arr.index.ssa, continuation_size(query->type)));
}

/* The pipeline compiler ORs internal, constant request flags into the
 * public ray flags. Each TraceRay site has its own private query. Keep an
 * unconditional opaque bit at that site to specialize candidate handling.
 * Application RayQuery variables may have several initializers, so no
 * public flags are inferred for them. */
static unsigned
static_request_flags(nir_src src)
{
   if (nir_src_is_const(src))
      return nir_src_as_uint(src);
   if (src.ssa->parent_instr->type != nir_instr_type_alu)
      return 0;
   nir_alu_instr *alu = nir_instr_as_alu(src.ssa->parent_instr);
   if (alu->op != nir_op_ior)
      return 0;
   return static_request_flags(alu->src[0].src) | static_request_flags(alu->src[1].src);
}

/* Native queries always register four fields. Additional fields can be
 * required even for a type-only consumer. The compiler probe validates the
 * selector order before exporting the number of fields in each group. */
static unsigned
query_return_flags(const char *profile, char minimum)
{
   const char *count = getenv(profile);
   if (!count || count[0] < minimum || count[0] > '6' || count[1]) {
      fprintf(stderr, "vortexpipe: %s requires a measured query return ABI\n", profile);
      abort();
   }
   return (count[0] >= '5' ? VX_RT_FLAG_READ_INSTANCE : 0) |
          (count[0] == '6' ? VX_RT_FLAG_READ_HIT_DATA : 0);
}

/* A variable may serve multiple consumers, including dynamically indexed
 * queries. Register the union of their fields at each submission. */
static unsigned
return_flags(nir_function_impl *impl, nir_variable *query_var)
{
   unsigned flags = query_return_flags("HACKRTCORE_TRACE_QUERY_RETURN_FIELDS", '4');
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic) continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_rq_load ||
             nir_deref_instr_get_variable(nir_src_as_deref(in->src[0])) != query_var)
            continue;
         switch (nir_intrinsic_ray_query_value(in)) {
         case nir_ray_query_value_intersection_geometry_index:
            flags |= query_return_flags("HACKRTCORE_TRACE_QUERY_GEOMETRY_FIELDS", '5');
            break;
         case nir_ray_query_value_intersection_primitive_index:
         case nir_ray_query_value_intersection_object_ray_origin:
         case nir_ray_query_value_intersection_object_ray_direction:
         case nir_ray_query_value_intersection_instance_id:
         case nir_ray_query_value_intersection_instance_custom_index:
         case nir_ray_query_value_intersection_instance_sbt_index:
         case nir_ray_query_value_intersection_object_to_world:
         case nir_ray_query_value_intersection_world_to_object:
            flags |= VX_RT_FLAG_READ_INSTANCE;
            break;
         default: break;
         }
      }
   }
   return flags;
}

bool
vp_nir_lower_ray_tracing_to_rtu(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   struct hash_table *states = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *continuations = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *returns = _mesa_pointer_hash_table_create(NULL);
   unsigned query_array_length = 1;
   bool progress = false;
   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic) continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         switch (in->intrinsic) {
         case nir_intrinsic_rq_initialize: case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_terminate: case nir_intrinsic_rq_confirm_intersection:
         case nir_intrinsic_rq_generate_intersection: case nir_intrinsic_rq_load: break;
         default: continue;
         }
         b.cursor = nir_before_instr(instr);
         nir_deref_instr *query = nir_src_as_deref(in->src[0]);
         nir_variable *var = nir_deref_instr_get_variable(query);
         struct hash_entry *entry = _mesa_hash_table_search(states, var);
         if (!entry) {
            unsigned flags = return_flags(impl, var);
            if (in->intrinsic == nir_intrinsic_rq_initialize) {
               unsigned known = static_request_flags(in->src[2]);
               if (known & VX_RT_FLAG_TRACE_PIPELINE)
                  flags |= known & (VX_RT_FLAG_TRACE_PIPELINE | VX_RT_FLAG_EXTRA_LEAVES_MASK |
                                    VX_RT_FLAG_OPAQUE);
            }
            _mesa_hash_table_insert(returns, var, (void *)(uintptr_t)flags);
            nir_variable *state = nir_local_variable_create(impl, state_type(var->type, Q_WORDS), var->name);
            entry = _mesa_hash_table_insert(states, var, state);
            unsigned offset = ALIGN(shader->scratch_size, 64);
            _mesa_hash_table_insert(continuations, var, (void *)(uintptr_t)offset);
            shader->scratch_size = offset + continuation_size(var->type);
            query_array_length = MAX2(query_array_length, continuation_size(var->type) /
               (VX_RT_QUERY_CONTEXT_BYTES + VX_RT_QUERY_SPILL_BYTES));
         }
         nir_deref_instr *state = state_deref(&b, query, entry->data);
         nir_def *result = NULL;
         switch (in->intrinsic) {
         case nir_intrinsic_rq_initialize:
            initialize(&b, in, state, (uintptr_t)_mesa_hash_table_search(returns, var)->data);
            break;
         case nir_intrinsic_rq_proceed:
            result = proceed(&b, state, continuation_address(&b, query,
               (uintptr_t)_mesa_hash_table_search(continuations, var)->data),
               (uintptr_t)_mesa_hash_table_search(returns, var)->data);
            break;
         case nir_intrinsic_rq_terminate:
            terminate(&b, state);
            break;
         case nir_intrinsic_rq_confirm_intersection:
            commit_candidate(&b, state);
            store(&b, state, Q_ACTION, nir_imm_int(&b, VX_RT_ACTION_ACCEPT));
            break;
         case nir_intrinsic_rq_generate_intersection: {
            nir_def *t = in->src[1].ssa;
            /* TraceRay lowers reportIntersection with both live bounds
             * before any-hit and generates only an accepted report. An
             * application rayQueryGenerateIntersection checks them here. */
            unsigned mode = (uintptr_t)_mesa_hash_table_search(returns, var)->data;
            if (!(mode & VX_RT_FLAG_TRACE_PIPELINE))
               nir_push_if(&b, nir_iand(&b, nir_fge(&b, t, load(&b, state, Q_MIN)),
                  nir_fge(&b, load(&b, state, Q_COMMITTED + VX_RT_HIT_T), t)));
            commit_candidate(&b, state);
            store(&b, state, Q_COMMITTED + VX_RT_HIT_T, t);
            store(&b, state, Q_ACTION, nir_imm_int(&b, VX_RT_ACTION_GENERATE));
            if (!(mode & VX_RT_FLAG_TRACE_PIPELINE))
               nir_pop_if(&b, NULL);
            break;
         }
         case nir_intrinsic_rq_load:
            result = query_value(&b, in, state,
               (uintptr_t)_mesa_hash_table_search(returns, var)->data);
            break;
         default: unreachable("ray query operation");
         }
         if (result) nir_def_rewrite_uses(&in->def, result);
         nir_instr_remove(instr);
         progress = true;
      }
   }
   _mesa_hash_table_destroy(states, NULL);
   _mesa_hash_table_destroy(continuations, NULL);
   _mesa_hash_table_destroy(returns, NULL);
   if (progress) {
      nir_progress(true, impl, nir_metadata_none);
      nir_lower_indirect_derefs(shader, nir_var_function_temp, query_array_length);
      nir_lower_vars_to_ssa(shader);
      nir_opt_dce(shader);
   }
   return progress;
}
