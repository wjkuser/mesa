/*
 * Copyright © 2024 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "lvp_private.h"
#include "lvp_acceleration_structure.h"
#include "nir/lvp_nir.h"
#include "nir_serialize.h"

/* Vortex RTU register-file slot ABI + wait-status codes (generated from
 * VX_types.toml). Used by the hardware ray-traversal path below, which lowers
 * VkTraceRaysKHR onto the RTU via the vortex_rt_* NIR intrinsics — the same
 * intrinsics vortexpipe already emits for VK_KHR_ray_query. */
#ifndef VP_HACKRTCORE
#include "VX_types.h"
#else
#include "scene_layout.h"
#include "registers.h"
#endif

#include "vk_pipeline.h"

#include "spirv/spirv.h"

#include "util/mesa-sha1.h"
#include "util/simple_mtx.h"
#include "util/blob.h"

static void
lvp_init_ray_tracing_groups(struct lvp_pipeline *pipeline,
                            const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   uint32_t i = 0;
   for (; i < create_info->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *group_info = create_info->pGroups + i;
      struct lvp_ray_tracing_group *dst = pipeline->rt.groups + i;

      dst->recursive_index = VK_SHADER_UNUSED_KHR;
      dst->ahit_index = VK_SHADER_UNUSED_KHR;
      dst->isec_index = VK_SHADER_UNUSED_KHR;

      switch (group_info->type) {
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
         if (group_info->generalShader != VK_SHADER_UNUSED_KHR) {
            dst->recursive_index = group_info->generalShader;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
         if (group_info->closestHitShader != VK_SHADER_UNUSED_KHR) {
            dst->recursive_index = group_info->closestHitShader;
         }
         if (group_info->anyHitShader != VK_SHADER_UNUSED_KHR) {
            dst->ahit_index = group_info->anyHitShader;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
         if (group_info->closestHitShader != VK_SHADER_UNUSED_KHR) {
            dst->recursive_index = group_info->closestHitShader;
         }
         if (group_info->intersectionShader != VK_SHADER_UNUSED_KHR) {
            dst->isec_index = group_info->intersectionShader;

            if (group_info->anyHitShader != VK_SHADER_UNUSED_KHR)
               dst->ahit_index = group_info->anyHitShader;
         }
         break;
      default:
         unreachable("Unimplemented VkRayTracingShaderGroupTypeKHR");
      }

      dst->handle.index = p_atomic_inc_return(&pipeline->device->group_handle_alloc);
      if (dst->ahit_index != VK_SHADER_UNUSED_KHR) {
         /* Reused any-hit stages have one identifier, independently of which
          * intersection stage or hit group invokes them. */
         for (unsigned j = 0; j < i; ++j) {
            if (pipeline->rt.groups[j].ahit_index == dst->ahit_index) {
               dst->handle.any_hit = pipeline->rt.groups[j].handle.any_hit;
               break;
            }
         }
         if (!dst->handle.any_hit)
            dst->handle.any_hit = p_atomic_inc_return(&pipeline->device->group_handle_alloc);
      }
   }

   if (!create_info->pLibraryInfo)
      return;

   uint32_t stage_base_index = create_info->stageCount;
   for (uint32_t library_index = 0; library_index < create_info->pLibraryInfo->libraryCount; library_index++) {
      VK_FROM_HANDLE(lvp_pipeline, library, create_info->pLibraryInfo->pLibraries[library_index]);
      for (uint32_t group_index = 0; group_index < library->rt.group_count; group_index++) {
         const struct lvp_ray_tracing_group *src = library->rt.groups + group_index;
         struct lvp_ray_tracing_group *dst = pipeline->rt.groups + i;

         dst->handle = src->handle;

         if (src->recursive_index != VK_SHADER_UNUSED_KHR)
            dst->recursive_index = stage_base_index + src->recursive_index;
         else
            dst->recursive_index = VK_SHADER_UNUSED_KHR;

         if (src->ahit_index != VK_SHADER_UNUSED_KHR)
            dst->ahit_index = stage_base_index + src->ahit_index;
         else
            dst->ahit_index = VK_SHADER_UNUSED_KHR;

         if (src->isec_index != VK_SHADER_UNUSED_KHR)
            dst->isec_index = stage_base_index + src->isec_index;
         else
            dst->isec_index = VK_SHADER_UNUSED_KHR;

         i++;
      }
      stage_base_index += library->rt.stage_count;
   }
}

static bool
lvp_lower_ray_tracing_derefs(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   bool progress = false;

   nir_builder _b = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &_b;

   nir_def *arg_offset = nir_load_shader_call_data_offset_lvp(b);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (!nir_deref_mode_is_one_of(deref, nir_var_shader_call_data |
                                       nir_var_ray_hit_attrib))
            continue;

         bool is_shader_call_data = nir_deref_mode_is(deref, nir_var_shader_call_data);

         deref->modes = nir_var_function_temp;
         progress = true;

         if (deref->deref_type == nir_deref_type_var) {
            b->cursor = nir_before_instr(&deref->instr);
            nir_def *offset = is_shader_call_data ? arg_offset : nir_imm_int(b, 0);
            nir_deref_instr *replacement =
               nir_build_deref_cast(b, offset, nir_var_function_temp, deref->var->type, 0);
            nir_def_replace(&deref->def, &replacement->def);
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
lvp_move_ray_tracing_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_ray_t_max:
      if (b->shader->info.stage == MESA_SHADER_INTERSECTION)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_world_direction:
      nir_instr_move(nir_before_impl(b->impl), &instr->instr);
      return true;
   default:
      return false;
   }
}

#ifdef VP_HACKRTCORE
/* Share resumed shaders' terminal preparation before the dispatcher return.
 * Initial raygen may bypass search-loop convergence barriers; its preparation
 * must remain on the original invocation path. */
static bool
lvp_terminal_region_safe(nir_cf_node *node, bool allow_halt)
{
   if (node->type == nir_cf_node_loop)
      return false;
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            if (!allow_halt || nir_instr_as_jump(instr)->type != nir_jump_halt)
               return false;
         } else if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_scratch:
            case nir_intrinsic_store_scratch:
            case nir_intrinsic_shader_clock:
            case nir_intrinsic_rt_trace_ray:
               break;
            default:
               return false;
            }
         } else if (instr->type != nir_instr_type_alu &&
                    instr->type != nir_instr_type_load_const &&
                    instr->type != nir_instr_type_phi &&
                    instr->type != nir_instr_type_undef) {
            return false;
         }
      }
   }
   return true;
}

static bool
lvp_collect_terminal_src(nir_src *src, void *data)
{
   util_dynarray_append((struct util_dynarray *)data, nir_src *, src);
   return true;
}

/* Exact structural keys for terminal regions. External operands use their
 * shared capture slot, constants their bits, and internal SSA/blocks their
 * local order. No runtime value, clock value, case or timing is inspected. */
struct lvp_tail_key {
   struct blob bytes;
   struct hash_table *defs, *blocks, *inputs;
   bool valid;
};

static void
lvp_tail_key_src(struct lvp_tail_key *k, nir_def *def)
{
   blob_write_uint32(&k->bytes, def->num_components);
   blob_write_uint32(&k->bytes, def->bit_size);
   if (def->parent_instr->type == nir_instr_type_load_const) {
      blob_write_uint32(&k->bytes, 0);
      nir_load_const_instr *c = nir_instr_as_load_const(def->parent_instr);
      for (unsigned i = 0; i < def->num_components; ++i)
         blob_write_uint64(&k->bytes, nir_const_value_as_uint(c->value[i], def->bit_size));
      return;
   }
   struct hash_entry *entry = _mesa_hash_table_search(k->defs, def);
   blob_write_uint32(&k->bytes, entry ? 1 : 2);
   if (!entry) entry = _mesa_hash_table_search(k->inputs, def);
   if (!entry || !entry->data) { k->valid = false; return; }
   blob_write_uint64(&k->bytes, (uintptr_t)entry->data);
}

static void
lvp_tail_key_node(struct lvp_tail_key *k, nir_cf_node *node)
{
   blob_write_uint32(&k->bytes, node->type);
   if (node->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(node);
      lvp_tail_key_src(k, nif->condition.ssa);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         lvp_tail_key_node(k, child);
      blob_write_uint32(&k->bytes, UINT32_MAX);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         lvp_tail_key_node(k, child);
      blob_write_uint32(&k->bytes, UINT32_MAX);
      return;
   }
   if (node->type != nir_cf_node_block) { k->valid = false; return; }
   nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
      if (instr->type == nir_instr_type_load_const) continue;
      blob_write_uint32(&k->bytes, instr->type);
      nir_def *def = nir_instr_def(instr);
      blob_write_uint32(&k->bytes, def ? def->num_components : 0);
      blob_write_uint32(&k->bytes, def ? def->bit_size : 0);
      switch (instr->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *a = nir_instr_as_alu(instr);
         blob_write_uint32(&k->bytes, a->op);
         blob_write_uint32(&k->bytes, a->exact);
         blob_write_uint32(&k->bytes, a->fp_fast_math);
         blob_write_uint32(&k->bytes, a->no_signed_wrap);
         blob_write_uint32(&k->bytes, a->no_unsigned_wrap);
         for (unsigned i = 0; i < nir_op_infos[a->op].num_inputs; ++i) {
            lvp_tail_key_src(k, a->src[i].src.ssa);
            for (unsigned j = 0; j < nir_ssa_alu_instr_src_components(a, i); ++j)
               blob_write_uint32(&k->bytes, a->src[i].swizzle[j]);
         }
         break;
      }
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         const nir_intrinsic_info *info = &nir_intrinsic_infos[in->intrinsic];
         blob_write_uint32(&k->bytes, in->intrinsic);
         blob_write_uint32(&k->bytes, in->num_components);
         for (unsigned i = 0; i < info->num_indices; ++i)
            blob_write_uint32(&k->bytes, in->const_index[i]);
         for (unsigned i = 0; i < info->num_srcs; ++i)
            lvp_tail_key_src(k, in->src[i].ssa);
         break;
      }
      case nir_instr_type_phi: {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_foreach_phi_src(src, phi) {
            struct hash_entry *e = _mesa_hash_table_search(k->blocks, src->pred);
            if (!e) { k->valid = false; break; }
            blob_write_uint64(&k->bytes, (uintptr_t)e->data);
            lvp_tail_key_src(k, src->src.ssa);
         }
         blob_write_uint32(&k->bytes, UINT32_MAX);
         break;
      }
      case nir_instr_type_jump:
         blob_write_uint32(&k->bytes, nir_instr_as_jump(instr)->type);
         break;
      default:
         k->valid = false;
         break;
      }
   }
   blob_write_uint32(&k->bytes, UINT32_MAX);
}

static bool
lvp_terminal_key(nir_cf_node *first, struct hash_table *inputs, struct blob *out)
{
   struct lvp_tail_key k = { .inputs = inputs, .valid = true };
   blob_init(&k.bytes);
   k.defs = _mesa_pointer_hash_table_create(NULL);
   k.blocks = _mesa_pointer_hash_table_create(NULL);
   uintptr_t def_index = 1, block_index = 1;
   for (nir_cf_node *node = first; node; node = nir_cf_node_next(node)) {
      nir_foreach_block_in_cf_node(block, node) {
         _mesa_hash_table_insert(k.blocks, block, (void *)block_index++);
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (def && instr->type != nir_instr_type_load_const)
               _mesa_hash_table_insert(k.defs, def, (void *)def_index++);
         }
      }
   }
   for (nir_cf_node *node = first; node; node = nir_cf_node_next(node))
      lvp_tail_key_node(&k, node);
   _mesa_hash_table_destroy(k.defs, NULL);
   _mesa_hash_table_destroy(k.blocks, NULL);
   *out = k.bytes;
   return k.valid && !out->out_of_memory;
}

/* A capture is lane-local. Two fields are aliases only if their incoming
 * scalar SSA values agree at each selected edge, including every loop phi
 * predecessor. Undef may agree with undef; it is not equal to a defined
 * value. Limit recursive matching conservatively. */
struct lvp_phi_pair { nir_scalar a, b; };
static bool
lvp_same_component(nir_scalar a, nir_scalar b, struct lvp_phi_pair *path, unsigned depth)
{
   a=nir_scalar_chase_movs(a); b=nir_scalar_chase_movs(b);
   if (a.def==b.def && a.comp==b.comp) return true;
   if (a.def->bit_size!=b.def->bit_size || depth>=24) return false;
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a)==nir_scalar_as_uint(b);
   if (nir_scalar_is_undef(a) && nir_scalar_is_undef(b)) return true;
   nir_instr *p=a.def->parent_instr, *q=b.def->parent_instr;
   if (p->type!=nir_instr_type_phi || q->type!=nir_instr_type_phi || p->block!=q->block) return false;
   for (unsigned i=0;i<depth;++i)
      if (a.def==path[i].a.def && b.def==path[i].b.def && a.comp==path[i].a.comp && b.comp==path[i].b.comp) return true;
   path[depth]=(struct lvp_phi_pair){a,b};
   nir_foreach_phi_src(src,nir_instr_as_phi(p)) {
      nir_phi_src *other=nir_phi_get_src_from_block(nir_instr_as_phi(q),src->pred);
      if (!other || !lvp_same_component(nir_get_scalar(src->src.ssa,a.comp),nir_get_scalar(other->src.ssa,b.comp),path,depth+1)) return false;
   }
   return true;
}
static nir_def *
lvp_capture_value(struct hash_table *map, nir_variable *slot)
{
   hash_table_foreach(map,e) if (e->data==slot) return (nir_def *)e->key;
   return NULL;
}

/* Sink a component-wise scaling DAG through a shared capture edge.
 * The cut has the same width as the original vector. Only pure, bit-identical
 * scalar ALU graphs closed over the input components are eligible. */
struct lvp_vecmap { unsigned n, count; nir_def *out[4], *in[4], *seq[32]; };
static int lvp_vec_ref(struct lvp_vecmap *m,nir_def *s) {
 for(unsigned i=0;i<m->n;++i) if(m->in[i]==s)return i;
 for(unsigned i=0;i<m->count;++i) if(m->seq[i]==s)return m->n+i;
 return -1;
}
static bool lvp_vec_walk(struct lvp_vecmap *m,nir_def *s,unsigned depth) {
 if(lvp_vec_ref(m,s)>=0)return true;
 if(depth>12 || s->num_components!=1 || s->parent_instr->type!=nir_instr_type_alu)return false;
 nir_alu_instr *alu=nir_instr_as_alu(s->parent_instr);
 switch(alu->op){case nir_op_fadd:case nir_op_fmul:case nir_op_ffma:case nir_op_fdiv:case nir_op_frsq:case nir_op_fsqrt:break; default:return false;}
 for(unsigned j=0;j<nir_op_infos[alu->op].num_inputs;j++)if(alu->src[j].src.ssa->num_components!=1||!lvp_vec_walk(m,alu->src[j].src.ssa,depth+1))return false;
 if(m->count>=ARRAY_SIZE(m->seq))return false;
 m->seq[m->count++]=s;return true;
}
static bool lvp_vec_match(nir_def *v,struct lvp_vecmap *m) {
 m->n=v->num_components;m->count=0;if(m->n<2 || m->n>4 || v->bit_size!=32)return false;
 nir_def *scale=NULL;
 for(unsigned i=0;i<m->n;i++){
  nir_scalar q=nir_scalar_resolved(v,i);if(q.def->num_components!=1 || !nir_scalar_is_alu(q))return false;
  nir_alu_instr *op=nir_instr_as_alu(q.def->parent_instr);
  if(op->op!=nir_op_fdiv && op->op!=nir_op_fmul)return false;
  if(i && scale!=op->src[1].src.ssa)return false;
  scale=op->src[1].src.ssa; m->out[i]=q.def;m->in[i]=op->src[0].src.ssa;
  if(m->in[i]->num_components!=1 || m->in[i]->bit_size!=32)return false;
 }
 for(unsigned i=0;i<m->n;i++) if(!lvp_vec_walk(m,m->out[i],0))return false;
 return true;
}
static bool lvp_vec_shape(struct lvp_vecmap *a,struct lvp_vecmap *b){
 if(a->n!=b->n||a->count!=b->count)return false;
 for(unsigned i=0;i<a->count;i++){
  nir_alu_instr *x=nir_instr_as_alu(a->seq[i]->parent_instr), *y=nir_instr_as_alu(b->seq[i]->parent_instr);
  if(x->op!=y->op || x->exact!=y->exact || x->fp_fast_math!=y->fp_fast_math || x->no_signed_wrap!=y->no_signed_wrap||x->no_unsigned_wrap!=y->no_unsigned_wrap)return false;
  for(unsigned j=0;j<nir_op_infos[x->op].num_inputs;j++)if(lvp_vec_ref(a,x->src[j].src.ssa)!=lvp_vec_ref(b,y->src[j].src.ssa))return false;
 }
 for(unsigned i=0;i<a->n;i++)if(lvp_vec_ref(a,a->out[i])!=lvp_vec_ref(b,b->out[i]))return false;
 return true;
}
static bool lvp_vec_edges(nir_builder *b,nir_def *v,struct lvp_vecmap *sample,bool emit,nir_def **raw,unsigned depth){
 if(depth>10)return false;
 if(v->parent_instr->type==nir_instr_type_undef){if(emit)*raw=v;return true;}
 if(v->parent_instr->type==nir_instr_type_phi){
  nir_phi_instr *phi=nir_instr_as_phi(v->parent_instr), *replacement=NULL;
  if(emit){replacement=nir_phi_instr_create(b->shader);nir_def_init(&replacement->instr,&replacement->def,v->num_components,v->bit_size);}
  nir_foreach_phi_src(src,phi){nir_def *edge=NULL; if(!lvp_vec_edges(b,src->src.ssa,sample,emit,&edge,depth+1))return false;if(emit)nir_phi_instr_add_src(replacement,src->pred,edge);}
  if(emit){b->cursor=nir_before_instr(&phi->instr);nir_builder_instr_insert(b,&replacement->instr);*raw=&replacement->def;}return true;
 }
 struct lvp_vecmap shape;if(!lvp_vec_match(v,&shape))return false;
 if(!sample->n)*sample=shape;else if(!lvp_vec_shape(sample,&shape))return false;
 if(emit){b->cursor=nir_before_instr(v->parent_instr);*raw=nir_vec(b,shape.in,shape.n);}return true;
}
static nir_def *lvp_vec_restore(nir_builder *b,nir_def *raw,struct lvp_vecmap *m){
 nir_def *values[36],*out[4];for(unsigned i=0;i<m->n;i++)values[i]=nir_channel(b,raw,i);
 for(unsigned i=0;i<m->count;i++){
  nir_alu_instr *op=nir_instr_as_alu(m->seq[i]->parent_instr),*alu=nir_alu_instr_clone(b->shader,op);
  for(unsigned j=0;j<nir_op_infos[op->op].num_inputs;j++) alu->src[j].src=nir_src_for_ssa(values[lvp_vec_ref(m,op->src[j].src.ssa)]);
  nir_builder_instr_insert(b,&alu->instr);values[m->n+i]=&alu->def;
 }
 for(unsigned i=0;i<m->n;i++)out[i]=values[lvp_vec_ref(m,m->out[i])];return nir_vec(b,out,m->n);
}

static void
lvp_defer_terminal_group(nir_shader *shader, struct util_dynarray *sites)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   unsigned count = util_dynarray_num_elements(sites, nir_instr *);
   nir_cf_list *tails = rzalloc_array(shader, nir_cf_list, count);
   struct hash_table **maps = rzalloc_array(shader, struct hash_table *, count);
   struct util_dynarray *srcs = rzalloc_array(shader, struct util_dynarray, count);
   struct util_dynarray *input_order = rzalloc_array(shader, struct util_dynarray, count);
   nir_variable *selected = nir_local_variable_create(impl, glsl_uint_type(), "terminal_region");
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, selected, nir_imm_int(&b, 0), 1);
   struct hash_table *shared_inputs = _mesa_pointer_hash_table_create(NULL);
   struct blob *keys = rzalloc_array(shader, struct blob, count);
   bool *valid_keys = rzalloc_array(shader, bool, count);
   unsigned *canonical = rzalloc_array(shader, unsigned, count);
   unsigned moved = 0;
   util_dynarray_foreach(sites, nir_instr *, site) {
      nir_block *last = (*site)->block;
      if (!nir_cf_node_is_last(&last->cf_node) ||
          !lvp_terminal_region_safe(&last->cf_node, true))
         continue;
      nir_cf_node *first = &last->cf_node;
      while (nir_cf_node_prev(first)) {
         nir_cf_node *prev = nir_cf_node_prev(first);
         if (!lvp_terminal_region_safe(prev, false)) break;
         first = prev;
      }
      if (first->type != nir_cf_node_block) first = nir_cf_node_next(first);
      if (first == &last->cf_node) continue;
      /* Captures precede the extracted region. Leave SSA merge blocks intact. */
      if (nir_block_first_instr(nir_cf_node_as_block(first)) &&
          nir_block_first_instr(nir_cf_node_as_block(first))->type == nir_instr_type_phi)
         continue;
      struct set *blocks = _mesa_pointer_set_create(NULL);
      struct util_dynarray sources;
      util_dynarray_init(&sources, NULL);
      for (nir_cf_node *node = first; node; node = nir_cf_node_next(node)) {
         nir_foreach_block_in_cf_node(block, node) {
            _mesa_set_add(blocks, block);
            nir_foreach_instr(instr, block)
               nir_foreach_src(instr, lvp_collect_terminal_src, &sources);
            nir_if *nif = nir_block_get_following_if(block);
            if (nif) util_dynarray_append(&sources, nir_src *, &nif->condition);
         }
      }
      struct hash_table *inputs = _mesa_pointer_hash_table_create(NULL);
      util_dynarray_init(&input_order[moved], NULL);
      b.cursor = nir_before_block(nir_cf_node_as_block(first));
      unsigned input_index = 0;
      util_dynarray_foreach(&sources, nir_src *, src) {
         nir_def *def = (*src)->ssa;
         if (_mesa_set_search(blocks, def->parent_instr->block) ||
             _mesa_hash_table_search(inputs, def)) continue;
         util_dynarray_append(&input_order[moved], nir_def *, def);
         if (def->parent_instr->type == nir_instr_type_load_const) {
            _mesa_hash_table_insert(inputs, def, NULL);
            continue;
         }
         const struct glsl_type *scalar = def->bit_size == 1 ?
            glsl_bool_type() : glsl_uintN_t_type(def->bit_size);
         const struct glsl_type *type = glsl_replace_vector_type(scalar, def->num_components);
         uintptr_t key = ((uintptr_t)input_index++ << 16) |
                         (def->num_components << 8) | def->bit_size;
         struct hash_entry *shared = _mesa_hash_table_search(shared_inputs, (void *)key);
         nir_variable *var = shared ? shared->data :
            nir_local_variable_create(impl, type, "terminal_input");
         if (!shared) {
            _mesa_hash_table_insert(shared_inputs, (void *)key, var);
            /* Captures belong to this invocation. Only lanes that select a
             * terminal region consume them, after their local capture store. */
            nir_builder init = nir_builder_at(nir_before_impl(impl));
            nir_store_var(&init, var,
                          nir_undef(&init, def->num_components, def->bit_size),
                          BITFIELD_MASK(def->num_components));
         }

         _mesa_hash_table_insert(inputs, def, var);
      }
      canonical[moved] = moved;
      valid_keys[moved] = lvp_terminal_key(first, inputs, &keys[moved]);
      for (unsigned i = 0; valid_keys[moved] && i < moved; ++i) {
         if (valid_keys[i] && keys[i].size == keys[moved].size &&
             !memcmp(keys[i].data, keys[moved].data, keys[i].size)) {
            canonical[moved] = canonical[i];
            break;
         }
      }
      util_dynarray_foreach(&input_order[moved], nir_def *, input) {
         struct hash_entry *e = _mesa_hash_table_search(inputs, *input);
         if (e->data) nir_store_var(&b, e->data, *input, BITFIELD_MASK((*input)->num_components));
      }
      /* Insert captures before the first old instruction, then split after
       * them so only original terminal instructions move. */
      nir_store_var(&b, selected, nir_imm_int(&b, canonical[moved] + 1), 1);
      nir_cursor begin = b.cursor;
      b.cursor = nir_cf_extract(&tails[moved], begin, nir_after_block(last));
      nir_jump(&b, nir_jump_return);
      /* Detached regions must not appear in the live implementation's SSA
       * use traversal while lower_returns repairs that implementation. */
      util_dynarray_foreach(&sources, nir_src *, src)
         if (_mesa_hash_table_search(inputs, (*src)->ssa))
            list_delinit(&(*src)->use_link);
      maps[moved] = inputs;
      srcs[moved] = sources;
      _mesa_set_destroy(blocks, NULL);
      moved++;
   }
   bool single_target = moved > 0;
   for (unsigned i = 0; i < moved; ++i)
      single_target &= canonical[i] == 0;
   struct hash_table *component_parent=_mesa_pointer_hash_table_create(NULL);
   struct hash_table *component_index=_mesa_pointer_hash_table_create(NULL);
   if(single_target) {
      hash_table_foreach(shared_inputs, se) {
         nir_variable *scalar=se->data;
         if(glsl_get_vector_elements(scalar->type)!=1) continue;
         hash_table_foreach(shared_inputs, ve) {
            nir_variable *vec=ve->data;
            if(glsl_get_vector_elements(vec->type)<2) continue;
            for(unsigned c=0;c<glsl_get_vector_elements(vec->type);++c) {
               bool alias=true;
               for(unsigned i=0;i<moved && alias;++i) {
                  nir_def *a=lvp_capture_value(maps[i],scalar), *b=lvp_capture_value(maps[i],vec);
                  struct lvp_phi_pair path[24];
                  alias=a && b && lvp_same_component(nir_get_scalar(a,0),nir_get_scalar(b,c),path,0);
               }
               if(!alias) continue;
               _mesa_hash_table_insert(component_parent,scalar,vec);
               _mesa_hash_table_insert(component_index,scalar,(void *)(uintptr_t)(c+1));
               break;
            }
            if(_mesa_hash_table_search(component_parent,scalar)) break;
         }
      }
   }
   struct hash_table *vecmaps=_mesa_pointer_hash_table_create(NULL);
   if(single_target){
    hash_table_foreach(shared_inputs,ve){
     nir_variable *vec=ve->data;unsigned n=glsl_get_vector_elements(vec->type);if(n<2||n>4) continue;
     struct lvp_vecmap *m=rzalloc(shader,struct lvp_vecmap);bool valid=true;nir_def *ignored;
     for(unsigned i=0;i<moved && valid;i++) {nir_def *v=lvp_capture_value(maps[i],vec);valid=v && lvp_vec_edges(&b,v,m,false,&ignored,0);}
     if(!valid || !m->n)continue;
     _mesa_hash_table_insert(vecmaps,vec,m);
     nir_foreach_block(block,impl){ nir_foreach_instr_safe(instr,block){
      if(instr->type!=nir_instr_type_intrinsic)continue;
      nir_intrinsic_instr *intr=nir_instr_as_intrinsic(instr);
      if(intr->intrinsic!=nir_intrinsic_store_deref || nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]))!=vec)continue;
      nir_def *raw=NULL;bool ok=lvp_vec_edges(&b,intr->src[1].ssa,m,true,&raw,0);assert(ok && raw);(void)ok;
      nir_src_rewrite(&intr->src[1],raw);
     }}
    }
   }
   if (single_target) {
      /* A single continuation target needs only a pending predicate. Keeping
       * this boolean lets SSA merge it with the same loop-return predicate. */
      nir_variable *pending = nir_local_variable_create(impl, glsl_bool_type(),
                                                       "terminal_pending");
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_deref ||
                nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) != selected)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_store_var(&b, pending, nir_imm_bool(&b, nir_src_as_uint(intr->src[1]) != 0), 1);
            nir_instr_remove(instr);
         }
      }
      selected = pending;
   }
   if (moved) {
      /* A lane exits the original function on every capturing edge.  It
       * therefore has no captured value on an original loop entry/backedge. */
      nir_foreach_block(block, impl) {
         nir_loop *loop = nir_block_get_following_loop(block);
         if (!loop) continue;
         nir_builder init = nir_builder_at(nir_after_phis(nir_loop_first_block(loop)));
         hash_table_foreach(shared_inputs, e) {
            nir_variable *var = e->data;
            unsigned n = glsl_get_vector_elements(var->type);
            nir_store_var(&init, var, nir_undef(&init, n, glsl_get_bit_size(var->type)),
                          BITFIELD_MASK(n));
         }
      }
      nir_progress(true, impl, nir_metadata_none);
      /* Every extracted tail sets pending immediately before returning. When
       * those are the only returns, pending is also the return predicate. */
      unsigned returns = 0;
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            returns += instr->type == nir_instr_type_jump &&
                       nir_instr_as_jump(instr)->type == nir_jump_return;
      struct set *old_locals = _mesa_pointer_set_create(NULL);
      nir_foreach_variable_in_list(var, &impl->locals)
         _mesa_set_add(old_locals, var);
      nir_lower_returns(shader);
      if (single_target && returns == moved) {
         nir_foreach_variable_in_list(var, &impl->locals) {
            if (_mesa_set_search(old_locals, var)) continue;
            nir_foreach_block(block, impl) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic) continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_load_deref ||
                      nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) != var)
                     continue;
                  b.cursor = nir_before_instr(instr);
                  nir_def_rewrite_uses(&intr->def, nir_load_var(&b, selected));
                  nir_instr_remove(instr);
               }
            }
         }
      }
      _mesa_set_destroy(old_locals, NULL);
      b.cursor = nir_after_impl(impl);
      for (unsigned i = 0; i < moved; ++i) {
         blob_finish(&keys[i]);
         if (canonical[i] != i) {
            nir_cf_delete(&tails[i]);
            util_dynarray_fini(&srcs[i]);
            util_dynarray_fini(&input_order[i]);
            _mesa_hash_table_destroy(maps[i], NULL);
            continue;
         }
         nir_def *target = nir_load_var(&b, selected);
         nir_push_if(&b, single_target ? target : nir_ieq_imm(&b, target, i + 1));
         struct hash_table *restored=_mesa_pointer_hash_table_create(NULL);
         util_dynarray_foreach(&input_order[i], nir_def *, input) {
            nir_def *old = *input;
            struct hash_entry *entry = _mesa_hash_table_search(maps[i], old);
            nir_def *replacement;
            if (entry->data) {
               struct hash_entry *vec=_mesa_hash_table_search(component_parent,entry->data);
               nir_variable *storage=vec ? vec->data : entry->data;
               struct hash_entry *saved=_mesa_hash_table_search(restored,storage);
               replacement=saved ? saved->data : nir_load_var(&b,storage);
               if(!saved){
                  struct hash_entry *map=_mesa_hash_table_search(vecmaps,storage);
                  if(map)replacement=lvp_vec_restore(&b,replacement,map->data);
                  _mesa_hash_table_insert(restored,storage,replacement);
               }
               if(vec){unsigned c=(uintptr_t)_mesa_hash_table_search(component_index,entry->data)->data-1;replacement=nir_channel(&b,replacement,c);}
            } else {
               nir_instr *constant = nir_instr_clone(shader, old->parent_instr);
               nir_builder_instr_insert(&b, constant);
               replacement = nir_instr_def(constant);
            }
            util_dynarray_foreach(&srcs[i], nir_src *, src)
               if ((*src)->ssa == old) nir_src_rewrite(*src, replacement);
         }
         util_dynarray_fini(&srcs[i]);
         util_dynarray_fini(&input_order[i]);
         _mesa_hash_table_destroy(maps[i], NULL);
         _mesa_hash_table_destroy(restored,NULL);
         b.cursor = nir_cf_reinsert(&tails[i], b.cursor);
         nir_pop_if(&b, NULL);
      }
      nir_progress(true, impl, nir_metadata_none);
      nir_validate_shader(shader, "deferred terminal regions");
      nir_validate_ssa_dominance(shader, "deferred terminal regions");
   }
   _mesa_hash_table_destroy(vecmaps,NULL);
   _mesa_hash_table_destroy(component_parent,NULL);
   _mesa_hash_table_destroy(component_index,NULL);
   _mesa_hash_table_destroy(shared_inputs, NULL);
}

/* Resume entries share a terminal return region. Initial raygen preparation
 * stays on each invocation's path before the common dispatcher rendezvous. */
static void
lvp_defer_terminal_regions(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   struct util_dynarray sites;
   util_dynarray_init(&sites, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_rt_trace_ray)
            util_dynarray_append(&sites, nir_instr *, instr);
      }
   }
   if (util_dynarray_num_elements(&sites, nir_instr *))
      lvp_defer_terminal_group(shader, &sites);
   util_dynarray_fini(&sites);
}



#endif

static VkResult
lvp_compile_ray_tracing_stages(struct lvp_pipeline *pipeline,
                               const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < create_info->stageCount; i++) {
      nir_shader *nir;
      result = lvp_spirv_to_nir(pipeline, create_info->pNext, create_info->pStages + i, &nir);
      if (result != VK_SUCCESS)
         return result;

      assert(!nir->scratch_size);
      if (nir->info.stage == MESA_SHADER_ANY_HIT ||
          nir->info.stage == MESA_SHADER_CLOSEST_HIT ||
          nir->info.stage == MESA_SHADER_INTERSECTION)
         nir->scratch_size = LVP_RAY_HIT_ATTRIBS_SIZE;

      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_function_temp | nir_var_shader_call_data | nir_var_ray_hit_attrib,
               glsl_get_natural_size_align_bytes);

      NIR_PASS(_, nir, lvp_lower_ray_tracing_derefs);

      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp, nir_address_format_32bit_offset);

      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lvp_move_ray_tracing_intrinsic,
               nir_metadata_control_flow, NULL);

      pipeline->rt.stages[i] = lvp_create_pipeline_nir(nir);
      if (!pipeline->rt.stages[i]) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         ralloc_free(nir);
         return result;
      }
      if (pipeline->layout)
         pipeline->shaders[nir->info.stage].push_constant_size = pipeline->layout->push_constant_size;
   }

   if (!create_info->pLibraryInfo)
      return result;

   for (uint32_t library_index = 0; library_index < create_info->pLibraryInfo->libraryCount; library_index++) {
      VK_FROM_HANDLE(lvp_pipeline, library, create_info->pLibraryInfo->pLibraries[library_index]);
      for (uint32_t stage_index = 0; stage_index < library->rt.stage_count; stage_index++) {
         lvp_pipeline_nir_ref(pipeline->rt.stages + i, library->rt.stages[stage_index]);
         if (pipeline->layout) {
            gl_shader_stage stage = pipeline->rt.stages[i]->nir->info.stage;
            pipeline->shaders[stage].push_constant_size = pipeline->layout->push_constant_size;
         }
         i++;
      }
   }

   return result;
}

static nir_def *
lvp_load_trace_ray_command_field(nir_builder *b, uint32_t command_offset,
                                 uint32_t num_components, uint32_t bit_size)
{
#ifdef VP_HACKRTCORE
   /* The dispatch dimensions and SBT bases/strides are launch constants.
    * The computed SBT record address still names global memory. */
   return nir_load_uniform(b, num_components, bit_size, nir_imm_int(b, 0),
                           .base = command_offset, .range = num_components * (bit_size / 8));
#else
   return nir_load_ssbo(b, num_components, bit_size, nir_imm_int(b, 0),
                        nir_imm_int(b, command_offset), .access = ACCESS_NON_WRITEABLE);
#endif
}

struct lvp_sbt_entry {
   nir_def *value;
   nir_def *shader_record_ptr;
};

static struct lvp_sbt_entry
lvp_load_sbt_entry(nir_builder *b, nir_def *index,
                   uint32_t command_offset, uint32_t index_offset)
{
   nir_def *addr = lvp_load_trace_ray_command_field(b, command_offset, 1, 64);

   if (index) {
      /* The 32 high bits of stride can be ignored. */
      nir_def *stride = lvp_load_trace_ray_command_field(
         b, command_offset + sizeof(VkDeviceSize) * 2, 1, 32);
      addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul(b, index, stride)));
   }

   return (struct lvp_sbt_entry) {
      .value = nir_build_load_global(b, 1, 32, nir_iadd_imm(b, addr, index_offset)),
      .shader_record_ptr = nir_iadd_imm(b, addr, LVP_RAY_TRACING_GROUP_HANDLE_SIZE),
   };
}

struct lvp_ray_traversal_state {
   nir_variable *origin;
   nir_variable *dir;
   nir_variable *inv_dir;
   nir_variable *bvh_base;
   nir_variable *current_node;
   nir_variable *stack_base;
   nir_variable *stack_ptr;
   nir_variable *stack;
   nir_variable *hit;

   nir_variable *instance_addr;
   nir_variable *sbt_offset_and_flags;
};

struct lvp_ray_tracing_state {
   nir_variable *bvh_base;
   nir_variable *flags;
   nir_variable *cull_mask;
   nir_variable *sbt_offset;
   nir_variable *sbt_stride;
   nir_variable *miss_index;
   nir_variable *origin;
   nir_variable *tmin;
   nir_variable *dir;
   nir_variable *tmax;

   nir_variable *instance_addr;
   nir_variable *primitive_id;
   nir_variable *geometry_id_and_flags;
   nir_variable *hit_kind;
   nir_variable *sbt_index;

   /* Hardware-traversal (RTU) path only: the RTU returns the instance custom
    * index as a value, not the instance-node device address the software path
    * reads it from, so stage it here and short-circuit the intrinsic. */
   nir_variable *rtu_instance_custom_index;
   nir_variable *rtu_instance_id;

   nir_variable *shader_record_ptr;
   nir_variable *stack_ptr;
   nir_variable *shader_call_data_offset;

   nir_variable *accept;
   nir_variable *terminate;
   nir_variable *opaque;

   struct lvp_ray_traversal_state traversal;
};

struct lvp_rt_function {
   nir_shader *stage;
   nir_function *function;
   unsigned trace_depth;
   unsigned resume_base;
#ifdef VP_HACKRTCORE
   bool structured;
#endif
};

struct lvp_callable_stage {
   nir_shader *stage;
   nir_shader **resumes;
   unsigned resume_count;
   unsigned entry;
   unsigned spill_base;
#ifdef VP_HACKRTCORE
   uint8_t code_sha1[20];
   bool structured;
#endif
   nir_variable *live_registers;
};

struct lvp_ray_tracing_pipeline_compiler {
   struct lvp_pipeline *pipeline;
   VkPipelineCreateFlags2KHR flags;

   struct lvp_ray_tracing_state state;

   struct util_dynarray functions;
   unsigned trace_depth;
   unsigned max_trace_depth;
   struct lvp_callable_stage *callables;
   nir_variable *callable_pc;
#ifdef VP_HACKRTCORE
   bool unified_calls;
   bool nested_traces;
   bool fixed_payload;
   uint32_t payload_offset;
   bool structured; /* Context of the function currently being lowered. */
   nir_variable *structured_callable_pc;
   nir_variable *return_target;
   bool resume_uses_record;
   uint32_t callable_deferred_tag;
   nir_variable *register_frame, *register_frame_data;
   nir_variable *raygen_pc, *raygen_resume;
   nir_variable *trace_args[11];
   unsigned isec_attribute_words;
   unsigned trace_extra_leaves;
   unsigned any_hit_entries;
#endif

   uint32_t raygen_size;
   uint32_t ahit_size;
   uint32_t chit_size;
   uint32_t miss_size;
   uint32_t isec_size;
   uint32_t callable_size;
};

#ifdef VP_HACKRTCORE
/* A lane returning from a trace can be ready for the next outer iteration
 * while its neighbours are still in the inner loop. Keep the loop state
 * per lane, but rendezvous at a single trace instruction. Zero means normal
 * execution. Other PCs name the site immediately preceding the continuation.
 * Each ancestor contains a contiguous interval of sites in source order. */
struct lvp_suspend {
   nir_def *pc;
   nir_def *args[11];
   struct hash_table *sites;
   struct hash_table *ends;
   struct hash_table *loop_site;
};

/* Guard the straight-line region before a marker or a nested scope.
 * Returning from a marker yields to the common trace in the outer loop. */
static void
lvp_guard_region(nir_builder *b, struct lvp_suspend *s, nir_cursor start,
                 nir_cf_node *end, nir_instr *condition)
{
   nir_cf_list part;
   nir_cursor stop = condition ? nir_before_instr(condition) : nir_before_cf_node(end);
   b->cursor = nir_cf_extract(&part, start, stop);
   nir_push_if(b, nir_ieq_imm(b, nir_load_reg(b, s->pc), 0));
   b->cursor = nir_cf_reinsert(&part, b->cursor);
   if (_mesa_hash_table_search(s->sites, end))
      nir_jump(b, nir_jump_return);
   nir_pop_if(b, NULL);
}

static void
lvp_save_trace(nir_builder *b, struct lvp_suspend *s,
               nir_intrinsic_instr *trace, unsigned id)
{
   b->cursor = nir_before_instr(&trace->instr);
   for (unsigned i = 0; i < ARRAY_SIZE(s->args); ++i)
      nir_store_reg(b, trace->src[i].ssa, s->args[i]);
   nir_store_reg(b, nir_imm_int(b, id), s->pc);
   nir_instr_remove(&trace->instr);
}

/* A single suspension with a straight-line continuation at a loop latch
 * resumes directly at the latch. Moving the return path to the preheader
 * avoids dispatching through the branch and the loop header a second time.
 * A conditional suspension shares a latch with the non-tracing path. Only
 * register operations and arithmetic can be duplicated on that edge. */
static bool
lvp_resume_latch(nir_builder *b, struct lvp_suspend *s,
                 nir_cf_node **scope, unsigned id)
{
   nir_cf_node *loop = *scope;
   struct hash_entry *entry = _mesa_hash_table_search(s->loop_site, loop);
   if (!entry || !entry->data ||
       nir_loop_has_continue_construct(nir_cf_node_as_loop(loop)))
      return false;

   nir_cf_node *marker = entry->data;
   nir_block *resume = nir_cf_node_as_block(nir_cf_node_next(marker));
   if (nir_cf_node_next(&resume->cf_node) || nir_block_ends_in_jump(resume))
      return false;

   nir_block *tail = NULL;
   if (marker->parent != loop) {
      nir_cf_node *arm = marker->parent;
      if (arm->type != nir_cf_node_if || arm->parent != loop)
         return false;
      tail = nir_cf_node_as_block(nir_cf_node_next(arm));
      if (nir_cf_node_next(&tail->cf_node))
         return false;
      nir_foreach_instr(ins, tail) {
         if (ins->type == nir_instr_type_alu || ins->type == nir_instr_type_load_const)
            continue;
         if (ins->type != nir_instr_type_intrinsic)
            return false;
         nir_intrinsic_op op = nir_instr_as_intrinsic(ins)->intrinsic;
         if (op != nir_intrinsic_load_reg && op != nir_intrinsic_store_reg)
            return false;
      }
   }

   nir_intrinsic_instr *trace = _mesa_hash_table_search(s->sites, marker)->data;
   if (nir_cf_node_next(&trace->instr.block->cf_node) != marker ||
       nir_block_last_instr(trace->instr.block) != &trace->instr)
      return false;

   nir_cf_list body;
   b->cursor = nir_cf_extract(&body, nir_before_cf_node(loop), nir_after_cf_node(loop));
   /* The marker's predicate dominates both normal and resumed entries. */
   nir_if *region = nir_push_if(b, nir_cf_node_as_if(marker)->condition.ssa);
   nir_push_if(b, nir_ieq_imm(b, nir_load_reg(b, s->pc), id));
   nir_store_reg(b, nir_imm_int(b, 0), s->pc);
   nir_foreach_instr_safe(ins, resume) {
      nir_instr_move(b->cursor, ins);
      b->cursor = nir_after_instr(ins);
   }
   if (tail) {
      struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
      nir_foreach_instr(ins, tail)
         nir_builder_instr_insert(b, nir_instr_clone_deep(b->shader, ins, remap));
      _mesa_hash_table_destroy(remap, NULL);
   }
   nir_pop_if(b, NULL);
   b->cursor = nir_cf_reinsert(&body, b->cursor);
   nir_pop_if(b, region);
   *scope = &region->cf_node;

   nir_cf_node_remove(marker);
   lvp_save_trace(b, s, trace, id);
   nir_jump(b, nir_jump_return);
   return true;
}

static void
lvp_resume_list(nir_builder *b, struct lvp_suspend *s, struct exec_list *list)
{
   /* Entries delimit the regions which can be skipped when resuming. */
   nir_cf_node *end = NULL;
   nir_instr *condition = NULL;
   for (nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_tail(list), node); node;) {
      nir_cf_node *prev = nir_cf_node_prev(node);
      struct hash_entry *e = _mesa_hash_table_search(s->ends, node);
      if (e) {
         if (end)
            lvp_guard_region(b, s, nir_after_cf_node(node), end, condition);
         condition = NULL;
         uintptr_t last = (uintptr_t)e->data;
         struct hash_entry *site = _mesa_hash_table_search(s->sites, node);
         if (site) {
            nir_intrinsic_instr *trace = site->data;
            lvp_save_trace(b, s, trace, last);
            b->cursor = nir_after_cf_node(node);
            nir_def *pc = nir_load_reg(b, s->pc);
            nir_store_reg(b, nir_bcsel(b, nir_ieq_imm(b, pc, last), nir_imm_int(b, 0), pc), s->pc);
         } else if (node->type == nir_cf_node_loop) {
            if (!lvp_resume_latch(b, s, &node, last))
               lvp_resume_list(b, s, &nir_cf_node_as_loop(node)->body);
         } else {
            nir_if *nif = nir_cf_node_as_if(node);
            /* The branch must read the saved predicate on re-entry, even
             * when the region which computed it has been skipped. */
            if (!nir_src_is_const(nif->condition)) {
               nir_intrinsic_instr *load = nir_instr_as_intrinsic(nif->condition.ssa->parent_instr);
               assert(load->intrinsic == nir_intrinsic_load_reg);
               b->cursor = nir_before_cf_node(node);
               nir_def *test = nir_load_reg(b, load->src[0].ssa);
               nir_src_rewrite(&nif->condition, test);
               condition = test->parent_instr;
            }
            lvp_resume_list(b, s, &nif->then_list);
            lvp_resume_list(b, s, &nif->else_list);
         }
         /* An earlier scope can be skipped when the saved PC lies
          * beyond its last site. On normal execution the PC is zero. */
         if (end && !site) {
            nir_cf_list part;
            b->cursor = nir_cf_extract(&part, nir_before_cf_node(node), nir_after_cf_node(node));
            nir_def *pc = nir_load_reg(b, s->pc);
            if (!condition)
               condition = pc->parent_instr;
            nir_if *scope = nir_push_if(b, nir_ult_imm(b, pc, last + 1));
            nir_cf_reinsert(&part, b->cursor);
            nir_pop_if(b, NULL);
            end = &scope->cf_node;
         } else {
            end = node;
         }
         prev = nir_cf_node_prev(end);
      }
      node = prev;
   }
   if (end)
      lvp_guard_region(b, s, nir_before_cf_list(list), end, condition);
}

static void
lvp_suspend_trace_loops(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   struct lvp_suspend s = {
      .sites = _mesa_pointer_hash_table_create(NULL),
      .ends = _mesa_pointer_hash_table_create(NULL),
      .loop_site = _mesa_pointer_hash_table_create(NULL),
   };
   struct util_dynarray calls;
   util_dynarray_init(&calls, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(ins, block) {
         if (ins->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_trace_ray)
            util_dynarray_append(&calls, nir_intrinsic_instr *, nir_instr_as_intrinsic(ins));
      }
   }
   /* An earlier DCE pass can remove all traces. */
   if (!util_dynarray_num_elements(&calls, nir_intrinsic_instr *))
      goto finish;
   nir_intrinsic_instr *first = *(nir_intrinsic_instr **)util_dynarray_begin(&calls);
   nir_def *constant[ARRAY_SIZE(s.args)] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(s.args); ++i) {
      if (!nir_src_is_const(first->src[i]))
         continue;
      nir_def *def = first->src[i].ssa;
      constant[i] = def;
      util_dynarray_foreach(&calls, nir_intrinsic_instr *, call) {
         nir_src src = (*call)->src[i];
         if (!nir_src_is_const(src) ||
             memcmp(nir_src_as_const_value(src), nir_src_as_const_value(first->src[i]),
                    def->num_components * sizeof(nir_const_value))) {
            constant[i] = NULL;
            break;
         }
      }
   }
   /* Isolate the shader body from invariant launch data. Empty ifs
    * split the basic blocks at each call without duplicating loop bodies. */
   nir_cf_list orig;
   nir_cf_list_extract(&orig, &impl->body);
   b.cursor = nir_after_impl(impl);
   nir_def *always = nir_imm_true(&b);
   nir_if *body = nir_push_if(&b, always);
   nir_cf_reinsert(&orig, b.cursor);
   nir_pop_if(&b, body);
   uintptr_t index = 0;
   util_dynarray_foreach(&calls, nir_intrinsic_instr *, call) {
      b.cursor = nir_after_instr(&(*call)->instr);
      nir_if *marker = nir_push_if(&b, always);
      nir_pop_if(&b, marker);
      _mesa_hash_table_insert(s.sites, &marker->cf_node, *call);
      ++index;
      for (nir_cf_node *p = &marker->cf_node; p != &body->cf_node; p = p->parent) {
         if (p->type == nir_cf_node_loop)
            _mesa_hash_table_insert(s.loop_site, p,
               _mesa_hash_table_search(s.ends, p) ? NULL : &marker->cf_node);
         _mesa_hash_table_insert(s.ends, p, (void *)index);
      }
   }
   nir_foreach_block(block, impl) {
      if (block == nir_start_block(impl))
         continue;
      nir_foreach_instr_safe(instr, block) {
         bool invariant = instr->type == nir_instr_type_load_const;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            switch (in->intrinsic) {
            case nir_intrinsic_load_ray_launch_id:
            case nir_intrinsic_load_ray_launch_size:
               invariant = true;
               break;
            case nir_intrinsic_load_const_buf_base_addr_lvp:
               invariant = nir_src_is_const(in->src[0]);
               break;
            default:
               break;
            }
         }
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_iadd && alu->def.bit_size == 64)
               invariant = alu->src[0].src.ssa->parent_instr->block == nir_start_block(impl) &&
                           alu->src[1].src.ssa->parent_instr->block == nir_start_block(impl);
         }
         if (invariant)
            nir_instr_move(nir_before_cf_node(&body->cf_node), instr);
      }
   }
   nir_rematerialize_derefs_in_use_blocks_impl(impl);
   nir_progress(true, impl, nir_metadata_none);
   /* Coalesce loop PHIs first, then make cross-region uses explicit.
    * After restructuring, rebuild SSA over the new back edge. */
   nir_convert_from_ssa(shader, true, false);
   nir_foreach_block(block, impl) {
      if (block != nir_start_block(impl))
         nir_lower_ssa_defs_to_regs_block(block);
   }
   s.pc = nir_decl_reg(&b, 1, 32, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(s.args); ++i)
      s.args[i] =
          nir_decl_reg(&b, first->src[i].ssa->num_components, first->src[i].ssa->bit_size, 0);
   lvp_resume_list(&b, &s, &body->then_list);
   nir_progress(true, impl, nir_metadata_none);
   nir_lower_returns(shader);
   /* Only declarations may precede the dispatch loop. In particular
    * nir_lower_returns initializes its exit flag on every iteration. */
   nir_cf_list step;
   nir_foreach_instr_safe(instr, nir_start_block(impl)) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_decl_reg)
         nir_instr_move(nir_before_impl(impl), instr);
   }
   nir_cursor start = nir_after_reg_decls(impl);
   nir_cf_extract(&step, start, nir_after_impl(impl));
   b.cursor = nir_after_impl(impl);
   nir_store_reg(&b, nir_imm_int(&b, 0), s.pc);
   nir_push_loop(&b);
   b.cursor = nir_cf_reinsert(&step, b.cursor);
   nir_break_if(&b, nir_ieq_imm(&b, nir_load_reg(&b, s.pc), 0));
   nir_def *a[ARRAY_SIZE(s.args)];
   for (unsigned i = 0; i < ARRAY_SIZE(a); ++i)
      a[i] = constant[i] ? constant[i] : nir_load_reg(&b, s.args[i]);
   nir_trace_ray(&b, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]);
   nir_pop_loop(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);
   nir_lower_reg_intrinsics_to_ssa(shader);
   nir_validate_shader(shader, "raygen suspension");
finish:
   util_dynarray_fini(&calls);
   _mesa_hash_table_destroy(s.sites, NULL);
   _mesa_hash_table_destroy(s.ends, NULL);
   _mesa_hash_table_destroy(s.loop_site, NULL);
}

static bool
lvp_trace_can_exit_loop(nir_block *call, nir_cf_node *loop)
{
   /* Follow the continuation up to (but not through) its next iteration.
    * If it can leave, lanes may reach two dynamic instances of one return PC. */
   nir_block *head = nir_loop_first_block(nir_cf_node_as_loop(loop));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(loop));
   struct set *seen = _mesa_pointer_set_create(NULL);
   struct util_dynarray todo;
   util_dynarray_init(&todo, NULL);
   util_dynarray_append(&todo, nir_block *, call);
   bool found = false;
   while (util_dynarray_num_elements(&todo, nir_block *)) {
      nir_block *b = util_dynarray_pop(&todo, nir_block *);
      if (_mesa_set_search(seen, b))
         continue;
      _mesa_set_add(seen, b);
      for (unsigned i = 0; i < 2; i++) {
         nir_block *next = b->successors[i];
         if (next == after) {
            found = true;
            break;
         }
         if (next && next != head)
            util_dynarray_append(&todo, nir_block *, next);
      }
      if (found)
         break;
   }
   util_dynarray_fini(&todo);
   _mesa_set_destroy(seen, NULL);
   return found;
}

/* Preserve the ray expressions already available before the loop test.
 * Raygen defers normalization and range calculation until the first trace.
 * Inline queries also prepare the normalized direction and upper bound. */
bool
lvp_keep_ray_inputs(nir_shader *shader)
{
   bool query = shader->info.stage == MESA_SHADER_COMPUTE;
   if (!query && shader->info.stage != MESA_SHADER_RAYGEN)
      return false;
   nir_intrinsic_op call = query ? nir_intrinsic_rq_initialize : nir_intrinsic_trace_ray;
   /* Source indices for origin, direction, and (inline) t_max. */
   const unsigned rq_args[] = {4, 6, 7};
   const unsigned rt_args[] = {6, 8};
   const unsigned *args = query ? rq_args : rt_args;
   unsigned count = query ? ARRAY_SIZE(rq_args) : ARRAY_SIZE(rt_args);
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != call)
            continue;
         nir_cf_node *loop = block->cf_node.parent;
         while (loop && loop->type != nir_cf_node_loop)
            loop = loop->parent;
         if (!loop)
            continue;
         nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(loop));
         nir_builder b = nir_builder_at(nir_after_block(pre));
         nir_intrinsic_instr *trace = nir_instr_as_intrinsic(instr);
         for (unsigned n = 0; n < count; ++n) {
            unsigned arg = args[n];
            for (unsigned i = 0; i < trace->src[arg].ssa->num_components; ++i) {
               nir_scalar s = nir_scalar_resolved(trace->src[arg].ssa, i);
               if (!query && arg == 8 && nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fdiv) {
                  nir_scalar d = nir_scalar_chase_alu_src(s, 1);
                  if (nir_scalar_is_alu(d) && nir_scalar_alu_op(d) == nir_op_fsqrt)
                     s = nir_scalar_chase_alu_src(s, 0);
               }
               if (!nir_scalar_is_alu(s) || s.def->bit_size != 32 ||
                   s.def->parent_instr->block != pre)
                  continue;
               nir_use(&b, nir_channel(&b, s.def, s.comp));
               progress = true;
            }
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* A nested traversal replaces the incoming ray. Move invariant system
 * values to stage entry before choosing the continuation spill set. SSA
 * liveness now keeps exactly the parent inputs needed after the trace. */
static bool
lvp_preserve_parent_inputs(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_load_ray_t_min:
         case nir_intrinsic_load_ray_t_max:
         case nir_intrinsic_load_ray_world_origin:
         case nir_intrinsic_load_ray_world_direction:
         case nir_intrinsic_load_ray_instance_custom_index:
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_ray_geometry_index:
         case nir_intrinsic_load_instance_id:
         case nir_intrinsic_load_ray_flags:
         case nir_intrinsic_load_ray_hit_kind:
         case nir_intrinsic_load_ray_world_to_object:
         case nir_intrinsic_load_ray_object_to_world:
         case nir_intrinsic_load_ray_object_origin:
         case nir_intrinsic_load_ray_object_direction:
         case nir_intrinsic_load_cull_mask:
         case nir_intrinsic_load_ray_triangle_vertex_positions:
            progress |= nir_instr_move(nir_before_impl(impl), instr);
            break;
         default:
            break;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* Preserve the loop instance that owns each returning lane. An outer
 * iteration can reach the same static trace again, or issue another
 * trace of its own, before all lanes finish the inner loop. */
static bool
lvp_needs_structured_trace_calls(nir_shader *shader)
{
   struct set *trace_loops = _mesa_pointer_set_create(NULL);
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_trace_ray)
            continue;
         nir_cf_node *scope = block->cf_node.parent;
         while (scope && scope->type != nir_cf_node_loop)
            scope = scope->parent;
         if (scope) {
            _mesa_set_add(trace_loops, scope);
            for (nir_cf_node *p = scope->parent; p; p = p->parent) {
               if (p->type != nir_cf_node_loop)
                  continue;
               if (lvp_trace_can_exit_loop(block, scope)) {
                  _mesa_set_destroy(trace_loops, NULL);
                  return true;
               }
               break;
            }
         }
         break;
      }
   }
   bool nested = false;
   set_foreach(trace_loops, it) {
      const nir_cf_node *loop = it->key;
      for (const nir_cf_node *scope = loop->parent; scope; scope = scope->parent) {
         if (scope->type == nir_cf_node_loop && _mesa_set_search(trace_loops, scope)) {
            nested = true;
            break;
         }
      }
      if (nested)
         break;
   }
   _mesa_set_destroy(trace_loops, NULL);
   return nested;
}
#endif

static uint32_t
lvp_ray_tracing_pipeline_compiler_get_stack_size(
   struct lvp_ray_tracing_pipeline_compiler *compiler, nir_function *function)
{
   util_dynarray_foreach(&compiler->functions, struct lvp_rt_function, entry)
      if (entry->function == function)
         return entry->stage->scratch_size;
#ifdef VP_HACKRTCORE
   if (function->is_entrypoint)
      return compiler->raygen_size;
#endif
   return 0;
}

static void
lvp_ray_tracing_state_init(nir_shader *nir, struct lvp_ray_tracing_state *state)
{
   state->bvh_base = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "bvh_base");
   state->flags = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "flags");
   state->cull_mask = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "cull_mask");
   state->sbt_offset = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_offset");
   state->sbt_stride = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_stride");
   state->miss_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "miss_index");
   state->origin = nir_variable_create(nir, nir_var_shader_temp, glsl_vec_type(3), "origin");
   state->tmin = nir_variable_create(nir, nir_var_shader_temp, glsl_float_type(), "tmin");
   state->dir = nir_variable_create(nir, nir_var_shader_temp, glsl_vec_type(3), "dir");
   state->tmax = nir_variable_create(nir, nir_var_shader_temp, glsl_float_type(), "tmax");

   state->instance_addr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "instance_addr");
   state->primitive_id = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "primitive_id");
   state->geometry_id_and_flags = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "geometry_id_and_flags");
   state->hit_kind = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "hit_kind");
   state->sbt_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_index");
   state->rtu_instance_custom_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "rtu_instance_custom_index");
   state->rtu_instance_id = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "rtu_instance_id");

   state->shader_record_ptr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "shader_record_ptr");
   state->stack_ptr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "stack_ptr");
   state->shader_call_data_offset = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "shader_call_data_offset");

   state->accept = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "accept");
   state->terminate = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "terminate");
   state->opaque = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "opaque");
}

static void
lvp_ray_traversal_state_init(nir_function_impl *impl, struct lvp_ray_traversal_state *state)
{
   state->origin = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.origin");
   state->dir = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.dir");
   state->inv_dir = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.inv_dir");
   state->bvh_base = nir_local_variable_create(impl, glsl_uint64_t_type(), "traversal.bvh_base");
   state->current_node = nir_local_variable_create(impl, glsl_uint_type(), "traversal.current_node");
   state->stack_base = nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_base");
   state->stack_ptr = nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_ptr");
   state->stack = nir_local_variable_create(impl, glsl_array_type(glsl_uint_type(), 24 * 2, 0), "traversal.stack");
   state->hit = nir_local_variable_create(impl, glsl_bool_type(), "traversal.hit");

   state->instance_addr = nir_local_variable_create(impl, glsl_uint64_t_type(), "traversal.instance_addr");
   state->sbt_offset_and_flags = nir_local_variable_create(impl, glsl_uint_type(), "traversal.sbt_offset_and_flags");
}

static nir_function *
lvp_call_ray_tracing_stage(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler, nir_shader *stage)
{
   nir_function *function = NULL;
#ifdef VP_HACKRTCORE
   bool structured = compiler->structured;
   if (stage->info.stage == MESA_SHADER_RAYGEN) {
      for (unsigned i = 0; i < compiler->pipeline->rt.stage_count; ++i)
         if (compiler->callables[i].stage == stage)
            structured = compiler->callables[i].structured;
   }
#endif
   util_dynarray_foreach(&compiler->functions, struct lvp_rt_function, entry) {
      if (entry->stage == stage && entry->trace_depth == compiler->trace_depth
#ifdef VP_HACKRTCORE
          && entry->structured == structured
#endif
          ) {
         function = entry->function;
         break;
      }
   }
   if (!function) {
      nir_function_impl *stage_entrypoint = nir_shader_get_entrypoint(stage);
      nir_function_impl *copy = nir_function_impl_clone(b->shader, stage_entrypoint);

      struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);

      nir_foreach_block(block, copy) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;

            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var ||
                deref->var->data.mode == nir_var_function_temp)
               continue;

            struct hash_entry *entry =
               _mesa_hash_table_search(var_remap, deref->var);
            if (!entry) {
               nir_variable *new_var = nir_variable_clone(deref->var, b->shader);
               nir_shader_add_variable(b->shader, new_var);
               entry = _mesa_hash_table_insert(var_remap,
                                               deref->var, new_var);
            }
            deref->var = entry->data;
         }
      }

      function = nir_function_create(
         b->shader, _mesa_shader_stage_to_string(stage->info.stage));
      nir_function_set_impl(function, copy);

      ralloc_free(var_remap);

      struct lvp_rt_function entry = {
         .stage = stage, .function = function,
#ifdef VP_HACKRTCORE
         .structured = structured,
#endif
         .trace_depth = compiler->trace_depth,
      };
      for (unsigned i = 0; i < compiler->pipeline->rt.stage_count; i++) {
         struct lvp_callable_stage *callable = &compiler->callables[i];
         if (callable->stage == stage)
            entry.resume_base = callable->entry + 1;
         for (unsigned j = 0; j < callable->resume_count; j++)
            if (callable->resumes[j] == stage)
               entry.resume_base = callable->entry + 1;
      }
      util_dynarray_append(&compiler->functions, struct lvp_rt_function, entry);
   }

   nir_build_call(b, function, 0, NULL);

   switch(stage->info.stage) {
   case MESA_SHADER_RAYGEN:
      compiler->raygen_size = MAX2(compiler->raygen_size, stage->scratch_size);
      break;
   case MESA_SHADER_ANY_HIT:
      compiler->ahit_size = MAX2(compiler->ahit_size, stage->scratch_size);
      break;
   case MESA_SHADER_CLOSEST_HIT:
      compiler->chit_size = MAX2(compiler->chit_size, stage->scratch_size);
      break;
   case MESA_SHADER_MISS:
      compiler->miss_size = MAX2(compiler->miss_size, stage->scratch_size);
      break;
   case MESA_SHADER_INTERSECTION:
      compiler->isec_size = MAX2(compiler->isec_size, stage->scratch_size);
      break;
   case MESA_SHADER_CALLABLE:
      compiler->callable_size = MAX2(compiler->callable_size, stage->scratch_size);
      break;
   default:
      unreachable("Invalid ray tracing stage");
      break;
   }
   return function;
}

/* Frames contain the caller's base, continuation, shader record and argument.
 * The compiler-provided scratch offsets occupy the preceding frame body. */
#define LVP_CALL_FRAME_HEADER_SIZE 32

static void
lvp_push_call_frame(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                    unsigned stack_size, nir_def *resume, nir_def *data_offset)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   nir_def *base = nir_load_var(b, state->stack_ptr);
#ifdef VP_HACKRTCORE
   if (compiler->register_frame && !compiler->structured) {
      /* The call graph has no nested trace or callable invocation here.
       * Every trace therefore starts at the root frame, including after a
       * suspended raygen resumes. Expose that invariant to scratch promotion. */
      base = nir_load_ray_tracing_stack_base_lvp(b);
      nir_def *record = nir_load_var(b, state->shader_record_ptr);
      nir_store_var(b, compiler->register_frame, nir_vec4(b,
         base, resume, nir_unpack_64_2x32_split_x(b, record),
         nir_unpack_64_2x32_split_y(b, record)), 0xf);
      nir_store_var(b, compiler->register_frame_data,
         nir_load_var(b, state->shader_call_data_offset), 1);
      nir_def *next = nir_iadd_imm(b, base, stack_size);
      nir_store_var(b, state->stack_ptr, next, 1);
      nir_store_var(b, state->shader_call_data_offset,
                    nir_isub(b, nir_iadd(b, base, data_offset), next), 1);
      return;
   }
#endif
   nir_def *header = nir_iadd_imm(b, base, ALIGN(stack_size, 16));
   bool save_record = true;
#ifdef VP_HACKRTCORE
   /* The active return target is a per-lane register. A nested call saves
    * the enclosing target; the selected continuation restores it. */
   if (compiler->return_target && !compiler->structured) {
      nir_store_scratch(b, nir_load_var(b, compiler->return_target), header, .align_mul = 4);
      nir_store_var(b, compiler->return_target, resume, 1);
      save_record = compiler->resume_uses_record;
   } else
#endif
   {
      nir_store_scratch(b, nir_vec2(b, base, resume), header,
                        .align_mul = 4, .write_mask = 3);
   }
   if (save_record)
      nir_store_scratch(b, nir_load_var(b, state->shader_record_ptr),
                        nir_iadd_imm(b, header, 8), .align_mul = 8);
   nir_store_scratch(b, nir_load_var(b, state->shader_call_data_offset),
                     nir_iadd_imm(b, header, 16), .align_mul = 4, .write_mask = 1);
   nir_def *next = nir_iadd_imm(b, header, LVP_CALL_FRAME_HEADER_SIZE);
   nir_store_var(b, state->stack_ptr, next, 1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_isub(b, nir_iadd(b, base, data_offset), next), 1);
}

static nir_variable *
lvp_callable_pc(struct lvp_ray_tracing_pipeline_compiler *compiler)
{
#ifdef VP_HACKRTCORE
   if (compiler->structured)
      return compiler->structured_callable_pc;
#endif
   return compiler->callable_pc;
}

static void
lvp_callable_push(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                  nir_intrinsic_instr *instr, unsigned stack_size, unsigned resume)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   lvp_push_call_frame(b, compiler, stack_size, nir_imm_int(b, resume), instr->src[1].ssa);
   struct lvp_sbt_entry callable_entry = lvp_load_sbt_entry(
      b, instr->src[0].ssa,
      offsetof(VkTraceRaysIndirectCommand2KHR, callableShaderBindingTableAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, state->shader_record_ptr, callable_entry.shader_record_ptr, 1);
   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;
      struct lvp_callable_stage *callable = &compiler->callables[group->recursive_index];
      if (!callable->stage || callable->stage->info.stage != MESA_SHADER_CALLABLE)
         continue;
      nir_push_if(b, nir_ieq_imm(b, callable_entry.value, group->handle.index));
      unsigned target = callable->entry;
#ifdef VP_HACKRTCORE
      if (!compiler->structured)
         target |= compiler->callable_deferred_tag;
#endif
      nir_store_var(b, lvp_callable_pc(compiler), nir_imm_int(b, target), 1);
      nir_pop_if(b, NULL);
   }
}

static void
lvp_restore_call_frame(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
#ifdef VP_HACKRTCORE
   if (compiler->register_frame && !compiler->structured) {
      nir_def *saved = nir_load_var(b, compiler->register_frame);
      nir_store_var(b, state->shader_record_ptr,
         nir_pack_64_2x32_split(b, nir_channel(b, saved, 2), nir_channel(b, saved, 3)), 1);
      nir_store_var(b, state->shader_call_data_offset,
         nir_load_var(b, compiler->register_frame_data), 1);
      nir_store_var(b, state->stack_ptr, nir_channel(b, saved, 0), 1);
      nir_store_var(b, lvp_callable_pc(compiler), nir_channel(b, saved, 1), 1);
      return;
   }
#endif
   nir_def *header = nir_iadd_imm(b, nir_load_var(b, state->stack_ptr), -LVP_CALL_FRAME_HEADER_SIZE);
   nir_def *saved = nir_load_scratch(b, 2, 32, header, .align_mul = 4);
   nir_store_var(b, state->shader_record_ptr,
                 nir_load_scratch(b, 1, 64, nir_iadd_imm(b, header, 8), .align_mul = 8), 1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_load_scratch(b, 1, 32, nir_iadd_imm(b, header, 16), .align_mul = 4), 1);
   nir_store_var(b, state->stack_ptr, nir_channel(b, saved, 0), 1);
   nir_store_var(b, lvp_callable_pc(compiler), nir_channel(b, saved, 1), 1);
}

static void
lvp_callable_pop(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler)
{
#ifdef VP_HACKRTCORE
   if (compiler->unified_calls && !compiler->structured) {
      /* Shader completion returns a reason to the common dispatcher. Frame
       * state is restored only after the departing shader group rejoins. */
      nir_store_var(b, lvp_callable_pc(compiler), nir_imm_int(b, UINT32_MAX - 2), 1);
      return;
   }
#endif
   lvp_restore_call_frame(b, compiler);
}

static void
lvp_execute_callable(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                     nir_intrinsic_instr *instr)
{
   unsigned size = lvp_ray_tracing_pipeline_compiler_get_stack_size(compiler, b->impl->function);
   lvp_callable_push(b, compiler, instr, size, 0);
   nir_push_loop(b);
   nir_def *pc = nir_load_var(b, lvp_callable_pc(compiler));
   nir_push_if(b, nir_ieq_imm(b, pc, 0));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   for (unsigned i = 0; i < compiler->pipeline->rt.stage_count; i++) {
      struct lvp_callable_stage *callable = &compiler->callables[i];
      if (!callable->stage || callable->stage->info.stage != MESA_SHADER_CALLABLE)
         continue;
      for (unsigned j = 0; j <= callable->resume_count; j++) {
         nir_push_if(b, nir_ieq_imm(b, pc, callable->entry + j));
         lvp_call_ray_tracing_stage(b, compiler,
                                   j ? callable->resumes[j - 1] : callable->stage);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_loop(b, NULL);
}

/* An intersection shader can be reused by hit groups with different any-hit
 * targets. Resolve that target from the current SBT record at report time. */
static bool
lvp_has_any_hit(struct lvp_pipeline *pipeline)
{
   for (unsigned i = 0; i < pipeline->rt.group_count; ++i)
      if (pipeline->rt.groups[i].ahit_index != VK_SHADER_UNUSED_KHR)
         return true;
   return false;
}

/* Library handles are device-wide. Map them to this pipeline's linked stages.
 * Slot zero is the null any-hit target. A shader reused by several groups
 * has a single entry, just as when shader handles are created. */
static bool
first_any_hit_binding(const struct lvp_pipeline *pipeline, unsigned slot)
{
   const struct lvp_ray_tracing_group *group = pipeline->rt.groups + slot;
   if (group->ahit_index == VK_SHADER_UNUSED_KHR)
      return false;
   for (unsigned j = 0; j < slot; ++j)
      if (pipeline->rt.groups[j].handle.any_hit == group->handle.any_hit)
         return false;
   return true;
}

#ifdef VP_HACKRTCORE
static uint64_t
any_hit_entry(const struct lvp_ray_tracing_group *group)
{
   return ((uint64_t)group->handle.any_hit << 32) | group->ahit_index;
}

static bool
lvp_init_any_hit_table(nir_shader *shader, struct lvp_ray_tracing_pipeline_compiler *compiler)
{
   const struct lvp_pipeline *pipeline = compiler->pipeline;
   size_t count = 1;
   for (unsigned i = 0; i < pipeline->rt.group_count; ++i)
      count += first_any_hit_binding(pipeline, i);
   if (count == 1)
      return true;
   if (count > UINT32_MAX / sizeof(uint64_t))
      return false;
   /* Created before any stages are inlined into the new pipeline shader. */
   assert(!shader->constant_data_size);
   uint64_t *table = rzalloc_array(shader, uint64_t, count);
   if (!table)
      return false;
   shader->constant_data = table;
   shader->constant_data_size = count * sizeof(*table);
   compiler->any_hit_entries = count;
   unsigned slot = 1;
   for (unsigned i = 0; i < pipeline->rt.group_count; ++i)
      if (first_any_hit_binding(pipeline, i))
         table[slot++] = any_hit_entry(pipeline->rt.groups + i);
   return true;
}
#endif

static void
lvp_call_any_hit(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                 nir_def *target)
{
#ifdef VP_HACKRTCORE
   if (!compiler->any_hit_entries)
      return;
   /* Native procedural reports issue a dependent global target lookup on
    * the SBT selector. Keep it at the report, including a null selector. */
   nir_def *slot = nir_imm_int(b, 0);
   unsigned next = 1;
   for (unsigned i = 0; i < compiler->pipeline->rt.group_count; ++i) {
      const struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (first_any_hit_binding(compiler->pipeline, i))
         slot = nir_bcsel(b, nir_ieq_imm(b, target, group->handle.any_hit),
                          nir_imm_int(b, next++), slot);
   }
   target = nir_load_constant(b, 1, 64, nir_imul_imm(b, slot, sizeof(uint64_t)),
                              .range = compiler->any_hit_entries * sizeof(uint64_t),
                              .align_mul = sizeof(uint64_t));
#endif
   for (unsigned i = 0; i < compiler->pipeline->rt.group_count; ++i) {
      struct lvp_ray_tracing_group *group = &compiler->pipeline->rt.groups[i];
      if (!first_any_hit_binding(compiler->pipeline, i))
         continue;
#ifdef VP_HACKRTCORE
      nir_push_if(b, nir_ieq_imm(b, target, any_hit_entry(group)));
#else
      nir_push_if(b, nir_ieq_imm(b, target, group->handle.any_hit));
#endif
      lvp_call_ray_tracing_stage(b, compiler,
         compiler->pipeline->rt.stages[group->ahit_index]->nir);
      nir_pop_if(b, NULL);
   }
}

struct lvp_lower_isec_intrinsic_state {
   struct lvp_ray_tracing_pipeline_compiler *compiler;
   nir_function *function;
};

static bool
lvp_lower_isec_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_report_ray_intersection)
      return false;

   struct lvp_lower_isec_intrinsic_state *isec_state = data;
   if (b->impl->function != isec_state->function)
      return false;
   struct lvp_ray_tracing_pipeline_compiler *compiler = isec_state->compiler;
   struct lvp_ray_tracing_state *state = &compiler->state;

   b->cursor = nir_after_instr(&instr->instr);

   nir_def *t = instr->src[0].ssa;
   nir_def *hit_kind = instr->src[1].ssa;

   nir_def *prev_accept = nir_load_var(b, state->accept);
   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);

   nir_variable *commit = nir_local_variable_create(b->impl, glsl_bool_type(), "commit");
   nir_store_var(b, commit, nir_imm_false(b), 0x1);

   nir_def *in_range = nir_iand(b, nir_fge(b, t, nir_load_var(b, state->tmin)), nir_fge(b, nir_load_var(b, state->tmax), t));
   nir_def *terminated = nir_iand(b, nir_load_var(b, state->terminate), nir_load_var(b, state->accept));
   nir_push_if(b, nir_iand(b, in_range, nir_inot(b, terminated)));
   {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);

      nir_store_var(b, state->tmax, t, 1);
      nir_store_var(b, state->hit_kind, hit_kind, 1);

      if (lvp_has_any_hit(compiler->pipeline)) {
         nir_def *prev_terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_imm_false(b), 0x1);

         nir_push_if(b, nir_inot(b, nir_load_var(b, state->opaque)));
         {
            nir_def *record = nir_load_var(b, state->shader_record_ptr);
            nir_def *target = nir_build_load_global(b, 1, 32,
               nir_iadd_imm(b, record,
                  (int)offsetof(struct lvp_ray_tracing_group_handle, any_hit) -
                  LVP_RAY_TRACING_GROUP_HANDLE_SIZE));
            lvp_call_any_hit(b, compiler, target);
         }
         nir_pop_if(b, NULL);

         nir_def *terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_ior(b, terminate, prev_terminate), 0x1);

         nir_push_if(b, terminate);
         nir_jump(b, nir_jump_return);
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, state->accept));
      {
         nir_store_var(b, commit, nir_imm_true(b), 0x1);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, state->accept, prev_accept, 0x1);
         nir_store_var(b, state->tmax, prev_tmax, 1);
         nir_store_var(b, state->hit_kind, prev_hit_kind, 1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_def_replace(&instr->def, nir_load_var(b, commit));

   return true;
}

static void
lvp_handle_aabb_intersection(nir_builder *b, struct lvp_leaf_intersection *intersection,
                             const struct lvp_ray_traversal_args *args,
                             const struct lvp_ray_flags *ray_flags)
{
   struct lvp_ray_tracing_pipeline_compiler *compiler = args->data;
   struct lvp_ray_tracing_state *state = &compiler->state;

   bool has_isec = false;
   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->isec_index != VK_SHADER_UNUSED_KHR) {
         has_isec = true;
         break;
      }
   }

   if (!has_isec)
      return;

   nir_store_var(b, state->accept, nir_imm_false(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);
   nir_store_var(b, state->opaque, intersection->opaque, 0x1);

   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags = nir_load_var(b, state->geometry_id_and_flags);

   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags, intersection->geometry_id_and_flags, 0x1);

   nir_def *geometry_id = nir_iand_imm(b, intersection->geometry_id_and_flags, 0xfffffff);
   nir_def *sbt_index =
      nir_iadd(b,
               nir_iadd(b, nir_load_var(b, state->sbt_offset),
                        nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags), 0xffffff)),
               nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));

   struct lvp_sbt_entry isec_entry = lvp_load_sbt_entry(
      b,
      sbt_index,
      offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, compiler->state.shader_record_ptr, isec_entry.shader_record_ptr, 0x1);

   /* Each SBT record identifies a single intersection entry. Only
    * unresolved lanes need to examine the remaining handles. */
   unsigned branches = 0;
   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->isec_index == VK_SHADER_UNUSED_KHR)
         continue;

      nir_shader *stage = compiler->pipeline->rt.stages[group->isec_index]->nir;

      nir_push_if(b, nir_ieq_imm(b, isec_entry.value, group->handle.index));
      nir_function *function = lvp_call_ray_tracing_stage(b, compiler, stage);
      nir_push_else(b, NULL);
      branches++;

      struct lvp_lower_isec_intrinsic_state isec_state = {
         .compiler = compiler,
         .function = function,
      };
      nir_shader_intrinsics_pass(b->shader, lvp_lower_isec_intrinsic,
                                 nir_metadata_none, &isec_state);
   }

   for (unsigned i = 0; i < branches; ++i)
      nir_pop_if(b, NULL);

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

#ifndef VP_HACKRTCORE
      nir_break_if(b, nir_load_var(b, state->terminate));
#endif
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags, prev_geometry_id_and_flags, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
lvp_handle_triangle_intersection(nir_builder *b,
                                 struct lvp_triangle_intersection *intersection,
                                 const struct lvp_ray_traversal_args *args,
                                 const struct lvp_ray_flags *ray_flags)
{
   struct lvp_ray_tracing_pipeline_compiler *compiler = args->data;
   struct lvp_ray_tracing_state *state = &compiler->state;

   nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);

   nir_def *barycentrics_offset = nir_load_var(b, state->stack_ptr);

   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags = nir_load_var(b, state->geometry_id_and_flags);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);
   nir_def *prev_barycentrics = nir_load_scratch(b, 2, 32, barycentrics_offset);

   nir_store_var(b, state->tmax, intersection->t, 0x1);
   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->base.primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags, intersection->base.geometry_id_and_flags, 0x1);
   nir_store_var(b, state->hit_kind,
                 nir_bcsel(b, intersection->frontface, nir_imm_int(b, 0xFE), nir_imm_int(b, 0xFF)), 0x1);

   nir_store_scratch(b, intersection->barycentrics, barycentrics_offset);

   nir_def *geometry_id = nir_iand_imm(b, intersection->base.geometry_id_and_flags, 0xfffffff);
   nir_def *sbt_index =
      nir_iadd(b,
               nir_iadd(b, nir_load_var(b, state->sbt_offset),
                        nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags), 0xffffff)),
               nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));

   nir_push_if(b, nir_inot(b, intersection->base.opaque));
   {
      struct lvp_sbt_entry ahit_entry = lvp_load_sbt_entry(
         b, sbt_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, any_hit));
      nir_store_var(b, state->shader_record_ptr, ahit_entry.shader_record_ptr, 1);
      lvp_call_any_hit(b, compiler, ahit_entry.value);
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

#ifndef VP_HACKRTCORE
      nir_break_if(b, nir_load_var(b, state->terminate));
#endif
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->tmax, prev_tmax, 0x1);
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags, prev_geometry_id_and_flags, 0x1);
      nir_store_var(b, state->hit_kind, prev_hit_kind, 0x1);
      nir_store_scratch(b, prev_barycentrics, barycentrics_offset);
   }
   nir_pop_if(b, NULL);
}

#ifdef VP_HACKRTCORE
static nir_def *
lvp_rtu_query_value(nir_builder *b, nir_def *query, nir_ray_query_value value,
                    bool committed)
{
   unsigned components = value == nir_ray_query_value_intersection_barycentrics ? 2 : 1;
   unsigned bits = value == nir_ray_query_value_intersection_front_face ||
                   value == nir_ray_query_value_intersection_candidate_aabb_opaque ? 1 : 32;
   return nir_rq_load(b, components, bits, query,
                     .ray_query_value = value, .committed = committed);
}

static void
lvp_rtu_instance(nir_builder *b, struct lvp_ray_tracing_state *state,
                 nir_def *query, nir_def *scene, bool committed)
{
   nir_def *id = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_instance_id, committed);
   nir_def *table = nir_build_load_global_constant(b, 1, 32,
      nir_iadd_imm(b, scene, RTU_SCENE_INSTANCE_TABLE_OFFSET));
   nir_def *address = nir_iadd(b, scene, nir_u2u64(b,
      nir_iadd(b, table, nir_imul_imm(b, id, RTU_INSTANCE_METADATA_BYTES))));
   nir_store_var(b, state->rtu_instance_id, id, 1);
   nir_store_var(b, state->rtu_instance_custom_index,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_instance_custom_index, committed), 1);
   nir_store_var(b, state->traversal.instance_addr, address, 1);
   nir_store_var(b, state->traversal.sbt_offset_and_flags,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_instance_sbt_index, committed), 1);
}

static void
lvp_trace_ray_query(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                    nir_def *scene, nir_def *flags, nir_def *mask,
                    nir_def *origin, nir_def *tmin, nir_def *direction, nir_def *tmax)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   nir_variable *variable = nir_local_variable_create(b->impl, glsl_uint_type(), "traversal_query");
   variable->data.ray_query = true;
   nir_def *query = &nir_build_deref_var(b, variable)->def;
   nir_rq_initialize(b, query, scene,
                    nir_ior_imm(b, flags, VX_RT_FLAG_TRACE_PIPELINE | VX_RT_FLAG_READ_HIT_DATA |
                                (compiler->trace_extra_leaves << VX_RT_FLAG_EXTRA_LEAVES_SHIFT)),
                    mask, origin, tmin, direction, tmax);
   struct lvp_ray_traversal_args args = { .data = compiler };
   struct lvp_ray_flags ray_flags = {
      .terminate_on_first_hit = nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
   };
   /* The first traversal installs the ray. Only a returned candidate enters
    * the callback loop. Later proceeds resume the returned traversal. */
   nir_push_if(b, nir_rq_proceed(b, 1, query));
   nir_push_loop(b);
   /* Traversal can commit a nearer opaque triangle before yielding a
    * candidate. RayTmax in the intersection shader and the report test
    * both consume the current bound, including a previous local hit. */
   nir_store_var(b, state->tmax,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_t, true), 1);
   lvp_rtu_instance(b, state, query, scene, false);
   struct lvp_leaf_intersection leaf = {
      .primitive_id = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_primitive_index, false),
      .geometry_id_and_flags = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_geometry_index, false),
      .opaque = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_candidate_aabb_opaque, false),
   };
   nir_store_var(b, state->accept, nir_imm_false(b), 1);
   nir_def *type = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_type, false);
   nir_push_if(b, nir_ieq_imm(b, type, 0));
   {
      struct lvp_triangle_intersection triangle = {
         .base = leaf,
         .t = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_t, false),
         .frontface = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_front_face, false),
         .barycentrics = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_barycentrics, false),
      };
      triangle.base.opaque = nir_imm_false(b);
      lvp_handle_triangle_intersection(b, &triangle, &args, &ray_flags);
      nir_push_if(b, nir_load_var(b, state->accept));
      nir_rq_confirm_intersection(b, query);
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      /* Only the declared intersection attributes can overwrite a
       * previously accepted hit's attributes. */
      nir_def *attributes[LVP_RAY_HIT_ATTRIBS_SIZE / 16];
      unsigned words = compiler->isec_attribute_words;
      for (unsigned i = 0; i < words; i += 4)
         attributes[i / 4] = nir_load_scratch(b, MIN2(4, words - i), 32,
            nir_iadd_imm(b, nir_load_var(b, state->stack_ptr), i * 4));
      lvp_handle_aabb_intersection(b, &leaf, &args, &ray_flags);
      nir_push_if(b, nir_load_var(b, state->accept));
      nir_rq_generate_intersection(b, query, nir_load_var(b, state->tmax));
      nir_push_else(b, NULL);
      for (unsigned i = 0; i < words; i += 4)
         nir_store_scratch(b, attributes[i / 4],
            nir_iadd_imm(b, nir_load_var(b, state->stack_ptr), i * 4));
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_iand(b, nir_load_var(b, state->accept), nir_load_var(b, state->terminate)));
   nir_rq_terminate(b, query);
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, query)));
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);

   nir_def *committed_type = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_type, true);
   nir_def *hit = nir_ine_imm(b, committed_type, 0);
   nir_store_var(b, state->traversal.hit, hit, 1);
   /* The committed attributes, instance record and SBT index are inputs to
    * the closest-hit invocation. A skipped hit returns its current payload. */
   nir_push_if(b, nir_iand(b, hit, nir_inot(b, nir_test_mask(
      b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask))));
   lvp_rtu_instance(b, state, query, scene, true);
   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 1);
   nir_store_var(b, state->primitive_id,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_primitive_index, true), 1);
   nir_def *geometry = lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_geometry_index, true);
   nir_store_var(b, state->geometry_id_and_flags, geometry, 1);
   nir_store_var(b, state->tmax,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_t, true), 1);
   nir_store_var(b, state->sbt_index, nir_iadd(b,
      nir_iadd(b, nir_load_var(b, state->sbt_offset), nir_load_var(b, state->traversal.sbt_offset_and_flags)),
      nir_imul(b, nir_load_var(b, state->sbt_stride), geometry)), 1);
   nir_push_if(b, nir_ieq_imm(b, committed_type, 1));
   nir_store_var(b, state->hit_kind, nir_bcsel(b,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_front_face, true),
      nir_imm_int(b, 0xfe), nir_imm_int(b, 0xff)), 1);
   nir_store_scratch(b,
      lvp_rtu_query_value(b, query, nir_ray_query_value_intersection_barycentrics, true),
      nir_load_var(b, state->stack_ptr));
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}
#endif

static void
lvp_trace_ray(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
              nir_intrinsic_instr *instr)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   if (compiler->trace_depth == compiler->max_trace_depth)
      return;
   compiler->trace_depth++;
   nir_variable *saved_vars[] = {
      state->bvh_base, state->flags, state->cull_mask, state->sbt_offset,
      state->sbt_stride, state->miss_index, state->origin, state->tmin,
      state->dir, state->tmax, state->instance_addr, state->primitive_id,
      state->geometry_id_and_flags, state->hit_kind, state->sbt_index,
      state->rtu_instance_custom_index, state->rtu_instance_id,
      state->shader_record_ptr, state->shader_call_data_offset,
      state->accept, state->terminate, state->opaque,
   };
   /* Raygen has no incoming ray state; retain its record and call data. */
   bool raygen = b->impl->function->is_entrypoint;
   util_dynarray_foreach(&compiler->functions, struct lvp_rt_function, entry) {
      if (entry->function == b->impl->function) {
         raygen = entry->stage->info.stage == MESA_SHADER_RAYGEN;
         break;
      }
   }
   nir_def *saved[ARRAY_SIZE(saved_vars)] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(saved_vars); ++i) {
      if (!raygen || saved_vars[i] == state->shader_record_ptr ||
          saved_vars[i] == state->shader_call_data_offset)
         saved[i] = nir_load_var(b, saved_vars[i]);
   }

   nir_def *accel_struct = instr->src[0].ssa;
   nir_def *flags = instr->src[1].ssa;
   nir_def *cull_mask = instr->src[2].ssa;
   nir_def *sbt_offset = nir_iand_imm(b, instr->src[3].ssa, 0xF);
   nir_def *sbt_stride = nir_iand_imm(b, instr->src[4].ssa, 0xF);
   nir_def *miss_index = nir_iand_imm(b, instr->src[5].ssa, 0xFFFF);
   nir_def *origin = instr->src[6].ssa;
   nir_def *tmin = instr->src[7].ssa;
   nir_def *dir = instr->src[8].ssa;
   nir_def *tmax = instr->src[9].ssa;
   nir_def *payload = instr->src[10].ssa;

   uint32_t stack_size =
      lvp_ray_tracing_pipeline_compiler_get_stack_size(compiler, b->impl->function);
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
#ifdef VP_HACKRTCORE
   if (compiler->unified_calls && !compiler->structured) {
      if (!compiler->nested_traces)
         lvp_push_call_frame(b, compiler, stack_size,
                             nir_load_var(b, compiler->raygen_resume), payload);
   } else
#endif
   {
      nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);
      nir_store_var(b, state->shader_call_data_offset, nir_iadd_imm(b, payload, -stack_size), 0x1);
   }

   lvp_ray_traversal_state_init(b->impl, &state->traversal);

   nir_store_var(b, state->bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->flags, flags, 0x1);
   nir_store_var(b, state->cull_mask, cull_mask, 0x1);
   nir_store_var(b, state->sbt_offset, sbt_offset, 0x1);
   nir_store_var(b, state->sbt_stride, sbt_stride, 0x1);
   nir_store_var(b, state->miss_index, miss_index, 0x1);
   nir_store_var(b, state->origin, origin, 0x7);
   nir_store_var(b, state->tmin, tmin, 0x1);
   nir_store_var(b, state->dir, dir, 0x7);
   nir_store_var(b, state->tmax, tmax, 0x1);

   nir_store_var(b, state->traversal.hit, nir_imm_false(b), 0x1);

#ifdef VP_HACKRTCORE
   /* A ray with an empty instance visibility mask cannot traverse.  Keep
    * miss dispatch and payload restoration in the surrounding driver. */
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, accel_struct, 0),
                          nir_ine_imm(b, nir_iand_imm(b, cull_mask, 0xff), 0)));
   /* Opacity controls which candidates the RTU reports. Terminal records and
    * any returned candidates use the same traversal protocol for every ray. */
   lvp_trace_ray_query(b, compiler, accel_struct, flags, cull_mask, origin, tmin, dir, tmax);
   nir_pop_if(b, NULL);
#else
   {
      nir_store_var(b, state->traversal.bvh_base, accel_struct, 0x1);
      nir_store_var(b, state->traversal.origin, origin, 0x7);
      nir_store_var(b, state->traversal.dir, dir, 0x7);
      nir_store_var(b, state->traversal.inv_dir, nir_frcp(b, dir), 0x7);
      nir_store_var(b, state->traversal.current_node, nir_imm_int(b, LVP_BVH_ROOT_NODE), 0x1);
      nir_store_var(b, state->traversal.stack_base, nir_imm_int(b, -1), 0x1);
      nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);

      struct lvp_ray_traversal_vars vars = {
         .tmax = nir_build_deref_var(b, state->tmax),
         .origin = nir_build_deref_var(b, state->traversal.origin),
         .dir = nir_build_deref_var(b, state->traversal.dir),
         .inv_dir = nir_build_deref_var(b, state->traversal.inv_dir),
         .bvh_base = nir_build_deref_var(b, state->traversal.bvh_base),
         .current_node = nir_build_deref_var(b, state->traversal.current_node),
         .stack_base = nir_build_deref_var(b, state->traversal.stack_base),
         .stack_ptr = nir_build_deref_var(b, state->traversal.stack_ptr),
         .stack = nir_build_deref_var(b, state->traversal.stack),
         .instance_addr = nir_build_deref_var(b, state->traversal.instance_addr),
         .sbt_offset_and_flags = nir_build_deref_var(b, state->traversal.sbt_offset_and_flags),
      };

      struct lvp_ray_traversal_args args = {
         .root_bvh_base = accel_struct,
         .flags = flags,
         .cull_mask = nir_ishl_imm(b, cull_mask, 24),
         .origin = origin,
         .tmin = tmin,
         .dir = dir,
         .vars = vars,
         .aabb_cb = (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR) ?
                    NULL : lvp_handle_aabb_intersection,
         .triangle_cb = (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR) ?
                        NULL : lvp_handle_triangle_intersection,
         .data = compiler,
      };

      nir_push_if(b, nir_ine_imm(b, accel_struct, 0));
      lvp_build_ray_traversal(b, &args);
      nir_pop_if(b, NULL);
   }
#endif

#ifdef VP_HACKRTCORE
   /* Keep a common return boundary for all active lanes. Dispatch the
    * smaller nonempty hit/miss cohort first, with hit winning ties.
    * The two masks are fixed before either cohort executes. */
   nir_variable *pending_shader = nir_local_variable_create(
      b->impl, glsl_uint_type(), "pending_shader");
   nir_store_var(b, pending_shader, nir_imm_int(b, 0), 1);
   nir_push_if(b, nir_load_var(b, state->traversal.hit));
   {
      nir_push_if(b, nir_inot(b, nir_test_mask(
         b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask)));
      struct lvp_sbt_entry entry = lvp_load_sbt_entry(
         b, nir_load_var(b, state->sbt_index),
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 1);
      nir_store_var(b, pending_shader, entry.value, 1);
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      struct lvp_sbt_entry entry = lvp_load_sbt_entry(
         b, miss_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 1);
      nir_store_var(b, pending_shader, entry.value, 1);
   }
   nir_pop_if(b, NULL);

   if (compiler->unified_calls && !compiler->structured) {
      nir_def *pending = nir_load_var(b, pending_shader);
      /* Target zero is the driver's empty shader. It participates in the
       * normal target selection and returns without changing ray payload. */
      nir_store_var(b, compiler->raygen_pc, nir_imm_int(b, 0), 1);
      for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; ++i) {
         struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;
         struct lvp_callable_stage *stage = &compiler->callables[group->recursive_index];
         if (!stage->stage || (stage->stage->info.stage != MESA_SHADER_CLOSEST_HIT &&
                               stage->stage->info.stage != MESA_SHADER_MISS))
            continue;
         nir_push_if(b, nir_ieq_imm(b, pending, group->handle.index));
         nir_store_var(b, compiler->raygen_pc, nir_imm_int(b, stage->entry), 1);
         nir_pop_if(b, NULL);
      }
      compiler->trace_depth--;
      return;
   }

   /* A traversal resolves one immutable target per invocation.
    * Rank the two cohorts once, before either can return. */
   nir_def *is_hit = nir_load_var(b, state->traversal.hit);
   nir_def *hits = nir_ballot(b, 1, 32, is_hit);
   nir_def *misses = nir_ballot(b, 1, 32, nir_inot(b, is_hit));
   nir_def *one_class = nir_ior(b, nir_ieq_imm(b, hits, 0),
                                nir_ieq_imm(b, misses, 0));
   /* Uniform results require no ranking. Count active lanes only for
    * divergent results, retaining hit-first dispatch on equal populations. */
   nir_push_if(b, nir_inot(b, one_class));
   nir_def *ordered = nir_uge(b, nir_bit_count(b, misses), nir_bit_count(b, hits));
   nir_push_else(b, NULL);
   nir_def *hit_only = nir_ine_imm(b, hits, 0);
   nir_pop_if(b, NULL);
   nir_def *choose_hit = nir_if_phi(b, ordered, hit_only);
   nir_def *pending = nir_load_var(b, pending_shader);
   nir_variable *turn = nir_local_variable_create(
      b->impl, glsl_bool_type(), "dispatch_hit");
   nir_store_var(b, turn, choose_hit, 1);
   nir_push_loop(b);
   nir_def *dispatch_hit = nir_load_var(b, turn);
   nir_store_var(b, turn, nir_inot(b, dispatch_hit), 1);
   nir_def *selected = nir_bcsel(b, nir_ieq(b, is_hit, dispatch_hit),
                                  pending, nir_imm_int(b, UINT32_MAX));
   /* Handle zero is reserved for a null shader.
    * Each invocation has exactly one selected pass and at most one match. */
   unsigned branches = 0;
   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;
      nir_shader *stage = compiler->pipeline->rt.stages[group->recursive_index]->nir;
      if (stage->info.stage != MESA_SHADER_CLOSEST_HIT &&
          stage->info.stage != MESA_SHADER_MISS)
         continue;
      nir_push_if(b, nir_ieq_imm(b, selected, group->handle.index));
      lvp_call_ray_tracing_stage(b, compiler, stage);
      nir_push_else(b, NULL);
      branches++;
   }
   for (unsigned i = 0; i < branches; ++i)
      nir_pop_if(b, NULL);
   /* Traversal returns one immutable hit or miss target per lane.
    * Select both classes in their measured order. A single-class warp
    * finishes in one pass. The second class always finishes in two.
    * No subgroup vote across diverging continuation iterations. */
   nir_break_if(b, nir_ior(b, one_class, nir_ine(b, dispatch_hit, choose_hit)));
   nir_pop_loop(b, NULL);
#else
   nir_push_if(b, nir_load_var(b, state->traversal.hit));
   {
      nir_def *skip_chit = nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
      nir_push_if(b, nir_inot(b, skip_chit));

      struct lvp_sbt_entry chit_entry = lvp_load_sbt_entry(
         b,
         nir_load_var(b, state->sbt_index),
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, chit_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
         struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->rt.stages[group->recursive_index]->nir;
         if (stage->info.stage != MESA_SHADER_CLOSEST_HIT)
            continue;

         nir_push_if(b, nir_ieq_imm(b, chit_entry.value, group->handle.index));
         lvp_call_ray_tracing_stage(b, compiler, stage);
         nir_pop_if(b, NULL);
      }

      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      struct lvp_sbt_entry miss_entry = lvp_load_sbt_entry(
         b,
         miss_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, miss_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
         struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->rt.stages[group->recursive_index]->nir;
         if (stage->info.stage != MESA_SHADER_MISS)
            continue;

         nir_push_if(b, nir_ieq_imm(b, miss_entry.value, group->handle.index));
         lvp_call_ray_tracing_stage(b, compiler, stage);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);

#endif

   nir_store_var(b, state->stack_ptr, stack_ptr, 0x1);
   for (unsigned i = 0; i < ARRAY_SIZE(saved_vars); ++i)
      if (saved[i])
         nir_store_var(b, saved_vars[i], saved[i], BITFIELD_MASK(saved[i]->num_components));
   compiler->trace_depth--;
}

static void
lvp_shader_wto_matrix(nir_builder *b, nir_def *address, nir_def *rows[3])
{
#ifdef VP_HACKRTCORE
   for (unsigned r = 0; r < 3; ++r)
      rows[r] = nir_build_load_global_constant(
         b, 4, 32, nir_iadd_imm(b, address, 48 + r * 16));
#else
   lvp_load_wto_matrix(b, address, NULL, rows);
#endif
}

static bool
lvp_lower_ray_tracing_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct lvp_ray_tracing_pipeline_compiler *compiler = data;
   struct lvp_ray_tracing_state *state = &compiler->state;

   compiler->trace_depth = 0;
#ifdef VP_HACKRTCORE
   compiler->structured = false;
#endif
   unsigned resume_base = 0;
   bool raygen = false;
   struct lvp_callable_stage *raygen_storage = NULL;
   util_dynarray_foreach(&compiler->functions, struct lvp_rt_function, entry) {
      if (entry->function == b->impl->function) {
         compiler->trace_depth = entry->trace_depth;
#ifdef VP_HACKRTCORE
         compiler->structured = entry->structured;
#endif
         resume_base = entry->resume_base;
         raygen = entry->stage->info.stage == MESA_SHADER_RAYGEN;
         if (raygen) {
            for (unsigned i = 0; i < compiler->pipeline->rt.stage_count; ++i) {
               struct lvp_callable_stage *candidate = &compiler->callables[i];
               if (candidate->stage == entry->stage)
                  raygen_storage = candidate;
               for (unsigned j = 0; j < candidate->resume_count; ++j)
                  if (candidate->resumes[j] == entry->stage)
                     raygen_storage = candidate;
            }
         }
         break;
      }
   }

   if (instr->type == nir_instr_type_jump) {
      nir_jump_instr *jump = nir_instr_as_jump(instr);
      if (jump->type == nir_jump_halt) {
         jump->type = nir_jump_return;
         return true;
      }
      return false;
   } else if (instr->type != nir_instr_type_intrinsic) {
      return false;
   }

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   nir_def *def = NULL;

   b->cursor = nir_before_instr(instr);

#ifdef VP_HACKRTCORE
   /* Raygen live values persist in registers across a shader dispatch. The
    * generic continuation pass names them with constant scratch offsets;
    * turn those slots into SSA-promotable variables before merging stages. */
   if (raygen_storage && raygen_storage->live_registers &&
       (intr->intrinsic == nir_intrinsic_load_scratch ||
        intr->intrinsic == nir_intrinsic_store_scratch)) {
      bool load = intr->intrinsic == nir_intrinsic_load_scratch;
      nir_src offset = intr->src[load ? 0 : 1];
      if (nir_src_is_const(offset) && nir_src_as_uint(offset) >= raygen_storage->spill_base) {
         unsigned word = (nir_src_as_uint(offset) - raygen_storage->spill_base) / 4;
         unsigned components = load ? intr->def.num_components : intr->src[0].ssa->num_components;
         unsigned bits = load ? intr->def.bit_size : intr->src[0].ssa->bit_size;
         nir_def *values[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < components; ++c) {
            if (!load && !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(c)))
               continue;
            nir_deref_instr *slot = nir_build_deref_array_imm(b,
               nir_build_deref_var(b, raygen_storage->live_registers), word + c * (bits / 32));
            nir_deref_instr *high = bits == 64 ? nir_build_deref_array_imm(b,
               nir_build_deref_var(b, raygen_storage->live_registers), word + c * 2 + 1) : NULL;
            if (load) {
               values[c] = nir_load_deref(b, slot);
               if (high)
                  values[c] = nir_pack_64_2x32_split(b, values[c], nir_load_deref(b, high));
               else if (bits != 32)
                  values[c] = nir_u2uN(b, values[c], bits);
            } else {
               nir_def *value = nir_channel(b, intr->src[0].ssa, c);
               nir_store_deref(b, slot, high ? nir_unpack_64_2x32_split_x(b, value) : nir_u2u32(b, value), 1);
               if (high)
                  nir_store_deref(b, high, nir_unpack_64_2x32_split_y(b, value), 1);
            }
         }
         if (load)
            nir_def_rewrite_uses(&intr->def, nir_vec(b, values, components));
         nir_instr_remove(instr);
         return true;
      }
   }
#endif

   switch (intr->intrinsic) {
   /* Ray tracing instructions */
#ifdef VP_HACKRTCORE
   case nir_intrinsic_rt_trace_ray:
      if (!raygen && !compiler->nested_traces) {
         lvp_trace_ray(b, compiler, intr);
         nir_store_var(b, lvp_callable_pc(compiler),
            nir_imm_int(b, resume_base + nir_intrinsic_call_idx(intr)), 1);
         break;
      }
      if (compiler->nested_traces) {
         /* The selected stage owns the caller's frame. Save its return
          * target before the common traversal loop consumes the ray. */
         uint32_t size = raygen ? compiler->raygen_size : nir_intrinsic_stack_size(intr);
         lvp_push_call_frame(b, compiler, size,
                             nir_imm_int(b, resume_base + nir_intrinsic_call_idx(intr)),
                             intr->src[10].ssa);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(compiler->trace_args); ++i)
         nir_store_var(b, compiler->trace_args[i], intr->src[i].ssa,
                       BITFIELD_MASK(intr->src[i].ssa->num_components));
      nir_store_var(b, compiler->raygen_resume,
         nir_imm_int(b, resume_base + nir_intrinsic_call_idx(intr)), 1);
      nir_store_var(b, compiler->raygen_pc, nir_imm_int(b, UINT32_MAX - 1), 1);
      break;
#endif
   case nir_intrinsic_rt_execute_callable:
#ifdef VP_HACKRTCORE
      if (raygen && !compiler->unified_calls) {
         lvp_execute_callable(b, compiler, intr);
         nir_store_var(b, compiler->raygen_pc,
            nir_imm_int(b, resume_base + nir_intrinsic_call_idx(intr)), 1);
         break;
      }
#endif
      lvp_callable_push(b, compiler, intr, nir_intrinsic_stack_size(intr),
                        resume_base + nir_intrinsic_call_idx(intr));
      break;
   case nir_intrinsic_rt_resume:
#ifdef VP_HACKRTCORE
      if (compiler->return_target && !compiler->structured) {
         nir_def *header = nir_iadd_imm(b, nir_load_var(b, state->stack_ptr),
                                        -LVP_CALL_FRAME_HEADER_SIZE);
         nir_store_var(b, compiler->return_target,
                       nir_load_scratch(b, 1, 32, header, .align_mul = 4), 1);
         if (compiler->resume_uses_record)
            nir_store_var(b, state->shader_record_ptr, nir_load_scratch(b, 1, 64,
               nir_iadd_imm(b, header, 8), .align_mul = 8), 1);
         nir_store_var(b, state->shader_call_data_offset, nir_load_scratch(b, 1, 32,
            nir_iadd_imm(b, header, 16), .align_mul = 4), 1);
         nir_def *base = raygen ? nir_load_ray_tracing_stack_base_lvp(b) :
            nir_iadd_imm(b, header, -(int)ALIGN(nir_intrinsic_stack_size(intr), 16));
         nir_store_var(b, state->stack_ptr, base, 1);
      }
#endif
      break;
   case nir_intrinsic_rt_return_amd:
#ifdef VP_HACKRTCORE
      if (raygen) {
         nir_store_var(b, compiler->raygen_pc, nir_imm_int(b, UINT32_MAX), 1);
         break;
      }
#endif
      lvp_callable_pop(b, compiler);
      break;
   case nir_intrinsic_execute_callable:
      lvp_execute_callable(b, compiler, intr);
      break;
   case nir_intrinsic_trace_ray:
      lvp_trace_ray(b, compiler, intr);
      break;
   case nir_intrinsic_ignore_ray_intersection: {
      nir_store_var(b, state->accept, nir_imm_false(b), 0x1);

      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   }
   case nir_intrinsic_terminate_ray: {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
      nir_store_var(b, state->terminate, nir_imm_true(b), 0x1);

      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   }
   /* Ray tracing system values */
   case nir_intrinsic_load_ray_launch_id:
      def = nir_load_global_invocation_id(b, 32);
      break;
   case nir_intrinsic_load_ray_launch_size:
      def = lvp_load_trace_ray_command_field(
         b, offsetof(VkTraceRaysIndirectCommand2KHR, width), 3, 32);
      break;
   case nir_intrinsic_load_shader_record_ptr:
      def = nir_load_var(b, state->shader_record_ptr);
      break;
   case nir_intrinsic_load_ray_t_min:
      def = nir_load_var(b, state->tmin);
      break;
   case nir_intrinsic_load_ray_t_max:
      def = nir_load_var(b, state->tmax);
      break;
   case nir_intrinsic_load_ray_world_origin:
      def = nir_load_var(b, state->origin);
      break;
   case nir_intrinsic_load_ray_world_direction:
      def = nir_load_var(b, state->dir);
      break;
   case nir_intrinsic_load_ray_instance_custom_index: {
      if (compiler->pipeline->device->pscreen->caps.driver_ray_queries) {
         def = nir_load_var(b, state->rtu_instance_custom_index);
         break;
      }
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *custom_instance_and_mask = nir_build_load_global(
         b, 1, 32,
         nir_iadd_imm(b, instance_node_addr, offsetof(struct lvp_bvh_instance_node, custom_instance_and_mask)));
      def = nir_iand_imm(b, custom_instance_and_mask, 0xFFFFFF);
      break;
   }
   case nir_intrinsic_load_primitive_id:
      def = nir_load_var(b, state->primitive_id);
      break;
   case nir_intrinsic_load_ray_geometry_index:
      def = nir_load_var(b, state->geometry_id_and_flags);
      def = nir_iand_imm(b, def, 0xFFFFFFF);
      break;
   case nir_intrinsic_load_instance_id: {
#ifdef VP_HACKRTCORE
      def = nir_load_var(b, state->rtu_instance_id);
#else
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      def = nir_build_load_global(
         b, 1, 32, nir_iadd_imm(b, instance_node_addr, offsetof(struct lvp_bvh_instance_node, instance_id)));
#endif
      break;
   }
   case nir_intrinsic_load_ray_flags:
      def = nir_load_var(b, state->flags);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      def = nir_load_var(b, state->hit_kind);
      break;
   case nir_intrinsic_load_ray_world_to_object: {
      unsigned c = nir_intrinsic_column(intr);
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      lvp_shader_wto_matrix(b, instance_node_addr, wto_matrix);

      nir_def *vals[3];
      for (unsigned i = 0; i < 3; ++i)
         vals[i] = nir_channel(b, wto_matrix[i], c);

      def = nir_vec(b, vals, 3);
      break;
   }
   case nir_intrinsic_load_ray_object_to_world: {
      unsigned c = nir_intrinsic_column(intr);
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *rows[3];
      unsigned matrix_offset = 0;
#ifndef VP_HACKRTCORE
      matrix_offset = offsetof(struct lvp_bvh_instance_node, otw_matrix);
#endif
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_build_load_global_constant(
            b, 4, 32,
            nir_iadd_imm(b, instance_node_addr, matrix_offset + r * 16));
      def = nir_vec3(b, nir_channel(b, rows[0], c), nir_channel(b, rows[1], c), nir_channel(b, rows[2], c));
      break;
   }
   case nir_intrinsic_load_ray_object_origin: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      lvp_shader_wto_matrix(b, instance_node_addr, wto_matrix);
      def = lvp_mul_vec3_mat(b, nir_load_var(b, state->origin), wto_matrix, true);
      break;
   }
   case nir_intrinsic_load_ray_object_direction: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      lvp_shader_wto_matrix(b, instance_node_addr, wto_matrix);
      def = lvp_mul_vec3_mat(b, nir_load_var(b, state->dir), wto_matrix, false);
      break;
   }
   case nir_intrinsic_load_cull_mask:
      def = nir_iand_imm(b, nir_load_var(b, state->cull_mask), 0xFF);
      break;
   /* Ray tracing stack lowering */
   case nir_intrinsic_load_scratch: {
      nir_def *base = nir_load_var(b, state->stack_ptr);
#ifdef VP_HACKRTCORE
      if (compiler->register_frame && !compiler->structured) {
         /* The non-nested call graph fixes each stage's frame location. */
         base = nir_load_ray_tracing_stack_base_lvp(b);
         if (!raygen)
            base = nir_iadd_imm(b, base, compiler->raygen_size);
      }
#endif
      nir_src_rewrite(&intr->src[0], nir_iadd(b, base, intr->src[0].ssa));
      return true;
   }
   case nir_intrinsic_store_scratch: {
      nir_def *base = nir_load_var(b, state->stack_ptr);
#ifdef VP_HACKRTCORE
      if (compiler->register_frame && !compiler->structured) {
         /* The non-nested call graph fixes each stage's frame location. */
         base = nir_load_ray_tracing_stack_base_lvp(b);
         if (!raygen)
            base = nir_iadd_imm(b, base, compiler->raygen_size);
      }
#endif
      nir_src_rewrite(&intr->src[1], nir_iadd(b, base, intr->src[1].ssa));
      return true;
   }
   case nir_intrinsic_load_ray_triangle_vertex_positions: {
      def = lvp_load_vertex_position(
         b, nir_load_var(b, state->instance_addr), nir_load_var(b, state->primitive_id),
         nir_intrinsic_column(intr));
      break;
   }
   /* Internal system values */
   case nir_intrinsic_load_shader_call_data_offset_lvp:
#ifdef VP_HACKRTCORE
      if (compiler->fixed_payload && !raygen)
         def = nir_imm_int(b, compiler->payload_offset - compiler->raygen_size);
      else
#endif
         def = nir_load_var(b, state->shader_call_data_offset);
      break;
   default:
      return false;
   }

   if (def)
      nir_def_rewrite_uses(&intr->def, def);
   nir_instr_remove(instr);

   return true;
}

static bool
lvp_lower_ray_tracing_stack_base(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_load_ray_tracing_stack_base_lvp)
      return false;

   b->cursor = nir_after_instr(&instr->instr);

   nir_def_replace(&instr->def, nir_imm_int(b, b->shader->scratch_size));

   return true;
}


static bool
lvp_continuation_uniform_source(nir_src *src, void *data)
{
   nir_instr *instr = src->ssa->parent_instr;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_ubo)
         return nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) == 0 &&
                nir_src_is_const(intr->src[1]);
   }
   if (instr->type == nir_instr_type_alu)
      return nir_foreach_src(instr, lvp_continuation_uniform_source, NULL);
   return nir_src_is_always_uniform(*src);
}

struct lvp_uniform_select_state {
   nir_block *before;
   struct util_dynarray *moves;
};

static bool lvp_collect_uniform_select_src(nir_src *src, void *data);

static bool
lvp_collect_uniform_select(nir_def *def, struct lvp_uniform_select_state *state)
{
   nir_instr *instr = def->parent_instr;
   if (nir_block_dominates(instr->block, state->before))
      return true;
   util_dynarray_foreach(state->moves, nir_instr *, item)
      if (*item == instr)
         return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_ubo ||
          !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
         return false;
   } else if (instr->type != nir_instr_type_alu &&
              instr->type != nir_instr_type_load_const) {
      return false;
   }
   if (!nir_foreach_src(instr, lvp_collect_uniform_select_src, state))
      return false;
   util_dynarray_append(state->moves, nir_instr *, instr);
   return true;
}

static bool
lvp_collect_uniform_select_src(nir_src *src, void *data)
{
   return lvp_collect_uniform_select(src->ssa, data);
}

/* Convert independently speculatable uniform merge values without flattening
 * the other computations in those branches. This keeps uniform expressions
 * available for continuation rematerialization rather than saving their PHIs. */
static void
lvp_select_uniform_continuation_values(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_foreach_block(block, impl) {
         if (nir_cf_node_is_first(&block->cf_node))
            continue;
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(prev);
         if (!lvp_continuation_uniform_source(&nif->condition, NULL) ||
             nif->control == nir_selection_control_dont_flatten)
            continue;
         nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(prev));
         nir_foreach_phi_safe(phi, block) {
            if (exec_list_length(&phi->srcs) != 2)
               continue;
            nir_phi_src *t = nir_phi_get_src_from_block(phi, nir_if_last_then_block(nif));
            nir_phi_src *f = nir_phi_get_src_from_block(phi, nir_if_last_else_block(nif));
            if (!t || !f || !lvp_continuation_uniform_source(&t->src, NULL) ||
                !lvp_continuation_uniform_source(&f->src, NULL))
               continue;
            struct util_dynarray moves;
            util_dynarray_init(&moves, NULL);
            struct lvp_uniform_select_state state = {before, &moves};
            if (lvp_collect_uniform_select(t->src.ssa, &state) &&
                lvp_collect_uniform_select(f->src.ssa, &state)) {
               util_dynarray_foreach(&moves, nir_instr *, item)
                  nir_instr_move(nir_before_cf_node(prev), *item);
               nir_builder b = nir_builder_at(nir_after_phis(block));
               nir_def *value = nir_bcsel(&b, nif->condition.ssa, t->src.ssa, f->src.ssa);
               nir_def_rewrite_uses(&phi->def, value);
               nir_instr_remove(&phi->instr);
            }
            util_dynarray_fini(&moves);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

/* Rematerialize small predicate expressions across shader calls. Keep larger
 * predicate computations guarded so a uniform choice skips the other arms.
 */
static void
lvp_prepare_continuation_predicates(nir_shader *shader)
{
   const nir_opt_peephole_select_options options = { .limit = 4 };
   NIR_PASS_V(shader, nir_opt_peephole_select, &options);
   lvp_select_uniform_continuation_values(shader);
   NIR_PASS_V(shader, nir_copy_prop);
   NIR_PASS_V(shader, nir_opt_constant_folding);
   NIR_PASS_V(shader, nir_opt_dce);
}

#ifdef VP_HACKRTCORE
/* Read the aligned block size, the half-row and single-row limits, then
 * one odd-group limit per doubling of the physical workgroup size. */
static unsigned
raygen_layout(struct lvp_pipeline *pipeline)
{
   const char *p = getenv("HACKRTCORE_DISPATCH_RAYGEN_LAYOUT");
   if (!p)
      return 0;
   char *end;
   unsigned long limit = strtoul(p, &end, 10);
   if (limit < 32 || limit > 1024 || !util_is_power_of_two_nonzero(limit))
      return 0;

   unsigned levels = util_logbase2(limit / 32);
   for (unsigned i = 0; i < 2 + levels; ++i) {
      if (*end != ',')
         return 0;
      p = end + 1;
      unsigned long value = strtoul(p, &end, 10);
      if (!(value & 1) || value > UINT_MAX)
         return 0;
      if (i == 0)
         pipeline->rt.half_rows = value;
      else if (i == 1)
         pipeline->rt.single_rows = value;
      else
         pipeline->rt.split_groups[i - 2] = value;
   }
   return *end || pipeline->rt.single_rows > pipeline->rt.half_rows ? 0 : limit;
}

/* Choose a compact subgroup rectangle within the image extents. Group
 * whole subgroups along the axis that avoids more padded blocks. */
static unsigned
ray_tile_width(uint32_t width, uint32_t height, unsigned threads,
               unsigned unit_x, unsigned unit_y)
{
   unsigned max_x = util_next_power_of_two(MIN2(width, threads));
   unsigned max_y = util_next_power_of_two(MIN2(height, threads));
   unsigned best = 0, excess = UINT_MAX, side = UINT_MAX;
   uint64_t blocks = UINT64_MAX;
   for (unsigned x = unit_x; x <= threads; x += unit_x) {
      unsigned y = threads / x;
      if (x * y != threads || y % unit_y)
         continue;
      unsigned spill = MAX2(DIV_ROUND_UP(x, max_x), DIV_ROUND_UP(y, max_y));
      unsigned span = MAX2(x, y);
      uint64_t count = (1 + (uint64_t)(width - 1) / x) * (1 + (height - 1) / y);
      /* Prefer compact rectangles. When pairing whole warps, avoid
       * rounding a three-tile edge up to four if the other axis packs
       * exactly. Compare the padded area in equal-sized blocks. */
      bool prefer = span < side || (span == side && count < blocks);
      if (best && unit_x * unit_y > 1 && span != side) {
         if (span > side)
            prefer = count <= blocks * 3 / 4;
         else
            prefer = blocks > count * 3 / 4;
      }
      if (spill < excess || (spill == excess && prefer)) {
         best = x;
         excess = spill;
         side = span;
         blocks = count;
      }
   }
   assert(best);
   return best;
}

/* Keep the physical block linear. Only the logical ray index is tiled:
 * the low bits of the thread index enumerate pixels inside one warp, the
 * remaining bits select its rectangle in the block. All stages and the
 * bounds check consume the same launch ID. */
static bool
lower_ray_tile(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_load_global_invocation_id)
      return false;
   const struct lvp_ray_tile *tile = data;
   unsigned wx = tile->warp_width, wy = 32 / wx;
   unsigned bx = tile->block_width, by = b->shader->info.workgroup_size[0] / bx;
   b->cursor = nir_before_instr(&instr->instr);
   nir_def *group = nir_load_workgroup_id(b);
   nir_def *id = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *warp = nir_udiv_imm(b, id, 32);
   nir_def *u = nir_umod_imm(b, warp, bx / wx);
   nir_def *v = nir_udiv_imm(b, warp, bx / wx);
   nir_def *x = nir_iadd(b, nir_imul_imm(b, u, wx), nir_umod_imm(b, id, wx));
   nir_def *y = nir_iadd(b, nir_imul_imm(b, v, wy), nir_udiv_imm(b, nir_umod_imm(b, id, 32), wx));
   x = nir_iadd(b, nir_imul_imm(b, nir_channel(b, group, 0), bx), x);
   y = nir_iadd(b, nir_imul_imm(b, nir_channel(b, group, 1), by), y);
   nir_def_replace(&instr->def, nir_vec3(b, x, y, nir_channel(b, group, 2)));
   return true;
}

static void *
compile_ray_grid(struct lvp_pipeline *pipeline, struct lvp_ray_tile *tile)
{
   struct lvp_shader *shader = &pipeline->shaders[MESA_SHADER_RAYGEN];
   nir_shader *nir = nir_shader_clone(NULL, shader->pipeline_nir->nir);
   if (tile) {
      nir->info.workgroup_size[0] = tile->threads;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_ray_tile, nir_metadata_control_flow, tile);
   }
   const struct nir_lower_compute_system_values_options options = {0};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &options);
   lvp_shader_optimize(nir);
   /* Tile variants are created during submission under the queue lock. */
   return lvp_shader_compile(pipeline->device, shader, nir, tile != NULL);
}

void *
lvp_ray_grid(struct lvp_pipeline *pipeline, uint32_t width, uint32_t height,
             uint32_t depth, struct pipe_grid_info *info)
{
   struct lvp_shader *shader = &pipeline->shaders[MESA_SHADER_RAYGEN];
   unsigned limit = shader->pipeline_nir->nir->info.workgroup_size[0];
   unsigned wx = ray_tile_width(width, height, 32, 1, 1);
   unsigned length = MAX2(width, height);
   unsigned breadth = MIN2(width, height);
   unsigned rows = 1 + (length - 1) / 16;
   /* A thin dispatch can use a 16x2 subgroup with one masked row to
    * avoid padding to the next full row. Its lanes stay in launch order. */
   if (breadth == 1 && length > 32 && (rows & 1) && rows <= pipeline->rt.half_rows)
      wx = width > height ? 16 : 2;

   unsigned threads = 32;
   if (width > wx || height > 32 / wx) {
      if (breadth <= 2) {
         unsigned pitch = width > height ? wx : 32 / wx;
         unsigned groups = 1 + (length - 1) / pitch;
         for (unsigned i = 0; threads < limit && groups > 1; ++i) {
            unsigned split = i == 0 && pitch == 16
               ? pipeline->rt.single_rows : pipeline->rt.split_groups[i];
            if ((groups & 1) && groups <= split)
               break;
            threads *= 2;
            groups = DIV_ROUND_UP(groups, 2);
         }
      } else {
         uint64_t warps = (1 + (uint64_t)(width - 1) / wx) *
                          (1 + (height - 1) / (32 / wx));
         while (threads < limit && threads / 32 < warps)
            threads *= 2;
      }
   }
   unsigned bx = ray_tile_width(width, height, threads, wx, 32 / wx);
   info->block[0] = threads;
   info->grid[0] = 1 + (width - 1) / bx;
   info->grid[1] = 1 + (height - 1) / (threads / bx);
   info->grid[2] = depth;
   if (bx == limit && threads == limit)
      return shader->shader_cso;

   for (struct lvp_ray_tile *tile = pipeline->rt.tiles; tile; tile = tile->next) {
      if (tile->warp_width == wx && tile->block_width == bx && tile->threads == threads)
         return tile->cso;
   }
   struct lvp_ray_tile *tile = calloc(1, sizeof(*tile));
   if (!tile)
      return NULL;
   tile->warp_width = wx;
   tile->block_width = bx;
   tile->threads = threads;
   tile->cso = compile_ray_grid(pipeline, tile);
   if (!tile->cso) {
      free(tile);
      return NULL;
   }
   tile->next = pipeline->rt.tiles;
   pipeline->rt.tiles = tile;
   return tile->cso;
}
#endif

#ifdef VP_HACKRTCORE
/* Vulkan application metadata selects a driver compilation context. Use the
 * measured trace policy for that context without matching client names to
 * compiler optimizations in the driver. */
static bool
lvp_trace_loop_policy(struct lvp_device *device, bool *suspend)
{
   const struct vk_app_info *app = &device->instance->vk.app_info;
   const char *application = getenv("HACKRTCORE_COMPILER_APPLICATION");
   const char *engine = getenv("HACKRTCORE_COMPILER_ENGINE");
   const char *versions = getenv("HACKRTCORE_COMPILER_VERSIONS");
   const char *loop = getenv("HACKRTCORE_COMPILER_TRACE_LOOP");
   char expected[40];
   snprintf(expected, sizeof(expected), "%u/%u/%u", app->app_version,
            app->engine_version, app->api_version);
   if (!application || strcmp(application, app->app_name ? app->app_name : "") ||
       !engine || strcmp(engine, app->engine_name ? app->engine_name : "") ||
       !versions || strcmp(versions, expected) ||
       !loop || (strcmp(loop, "continue") && strcmp(loop, "reconverge"))) {
      mesa_loge("RT compiler profile missing or incompatible with VkApplicationInfo");
      return false;
   }
   *suspend = !strcmp(loop, "continue");
   return true;
}
#endif

static void
lvp_compile_ray_tracing_pipeline(struct lvp_pipeline *pipeline,
                                 const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE,
      pipeline->device->pscreen->get_compiler_options(pipeline->device->pscreen, PIPE_SHADER_IR_NIR, MESA_SHADER_COMPUTE),
      "ray tracing pipeline");
   nir_builder *b = &_b;

#ifdef VP_HACKRTCORE
   b->shader->num_uniforms = sizeof(VkTraceRaysIndirectCommand2KHR);
   unsigned width = raygen_layout(pipeline);
   if (!width) {
      mesa_loge("Missing or invalid raygen distribution layout");
      ralloc_free(b->shader);
      return;
   }
   b->shader->info.workgroup_size[0] = width;
#else
   b->shader->info.workgroup_size[0] = 8;
#endif

   struct lvp_ray_tracing_pipeline_compiler compiler = {
      .pipeline = pipeline,
      .flags = vk_rt_pipeline_create_flags(create_info),
      .max_trace_depth = create_info->maxPipelineRayRecursionDepth,
   };
#ifdef VP_HACKRTCORE
   if (!lvp_init_any_hit_table(b->shader, &compiler)) {
      ralloc_free(b->shader);
      return;
   }
#endif
   compiler.callables = calloc(pipeline->rt.stage_count, sizeof(*compiler.callables));
   lvp_ray_tracing_state_init(b->shader, &compiler.state);
   util_dynarray_init(&compiler.functions, NULL);
   compiler.callable_pc = nir_variable_create(b->shader, nir_var_shader_temp,
                                              glsl_uint_type(), "callable_pc");
#ifdef VP_HACKRTCORE
   /* A common dispatcher lets completed shader-call subgroups resume their
    * callers while other subgroups still have pending calls. A nested
    * trace saves the active continuation before issuing its child. */
   bool has_callable = false;
   bool nested_trace = false;
   bool other_trace = false;
   bool has_flat_raygen = false;
   bool has_structured_raygen = false;
   unsigned trace_locals = 0;
   compiler.structured_callable_pc = compiler.callable_pc;
   compiler.unified_calls = create_info->maxPipelineRayRecursionDepth <= 1;
   for (unsigned i = 0; i < pipeline->rt.stage_count; ++i) {
      nir_shader *stage = pipeline->rt.stages[i]->nir;
      has_callable |= stage->info.stage == MESA_SHADER_CALLABLE;
      if (stage->info.stage == MESA_SHADER_INTERSECTION) {
         const char *width = getenv("HACKRTCORE_COMPILER_TRACE_GROUP_LEAVES");
         if (!width || width[0] < '1' || width[0] > '3' || width[1]) {
            mesa_loge("Missing or invalid compiler trace leaf group");
            abort();
         }
         compiler.trace_extra_leaves = width[0] - '1';
         nir_foreach_variable_with_modes(attr, stage, nir_var_ray_hit_attrib) {
            unsigned size = glsl_get_explicit_size(attr->type, false);
            assert(size <= LVP_RAY_HIT_ATTRIBS_SIZE);
            compiler.isec_attribute_words =
               MAX2(compiler.isec_attribute_words, DIV_ROUND_UP(size, 4));
         }
      }
      if (stage->info.stage == MESA_SHADER_RAYGEN) {
         compiler.callables[i].structured = lvp_needs_structured_trace_calls(stage);
         has_flat_raygen |= !compiler.callables[i].structured;
         has_structured_raygen |= compiler.callables[i].structured;
         continue;
      }
      nir_foreach_function_impl(impl, stage) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_trace_ray) {
                  compiler.unified_calls = false;
                  if (stage->info.stage == MESA_SHADER_CLOSEST_HIT || stage->info.stage == MESA_SHADER_MISS)
                     nested_trace = true;
                  else
                     other_trace = true;
               }
            }
         }
      }
   }
   bool leaf_raygen = compiler.unified_calls && !has_callable;
   bool suspend_loops = false;
   const char *merged = getenv("HACKRTCORE_COMPILER_TRACE_MERGED_INPUTS");
   if (!merged || (strcmp(merged, "spill") && strcmp(merged, "recompute"))) {
      mesa_loge("Missing or invalid ray input continuation policy");
      abort();
   }
   if (leaf_raygen && has_structured_raygen &&
       !lvp_trace_loop_policy(pipeline->device, &suspend_loops)) {
      util_dynarray_fini(&compiler.functions);
      free(compiler.callables);
      ralloc_free(b->shader);
      return;
   }
   /* Nested closest-hit and miss shaders use the same lane dispatcher
    * as their raygen caller. Structured raygen loops and callable stacks
    * have independent lifetimes and keep their own dispatch paths. */
   compiler.nested_traces = nested_trace && !other_trace && has_flat_raygen &&
      !has_callable && !has_structured_raygen && !pipeline->rt.dynamic_stack_size;
   compiler.unified_calls &= has_flat_raygen;
   compiler.unified_calls |= compiler.nested_traces;
   /* One non-nested frame can remain in registers, like raygen live values.
    * Nested callable frames retain independently addressed stack storage. */
   if (compiler.unified_calls && !has_callable && !compiler.nested_traces) {
      /* Every reachable raygen uses the same fixed frame. If its calls
       * also share a payload address, the callee receives that value
       * directly in its frame. Constant payload and attribute slots can
       * then stay in registers through intersection and closest-hit. */
      bool same = !has_structured_raygen;
      bool seen = false;
      for (unsigned i = 0; i < pipeline->rt.stage_count; ++i) {
         nir_shader *rg = pipeline->rt.stages[i]->nir;
         if (rg->info.stage != MESA_SHADER_RAYGEN)
            continue;
         nir_foreach_block(block, nir_shader_get_entrypoint(rg)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic != nir_intrinsic_trace_ray)
                  continue;
               if (!nir_src_is_const(in->src[10])) {
                  same = false;
                  continue;
               }
               uint32_t offset = nir_src_as_uint(in->src[10]);
               same &= !seen || compiler.payload_offset == offset;
               compiler.payload_offset = offset;
               seen = true;
            }
         }
      }
      compiler.fixed_payload = same && seen;
      compiler.register_frame = nir_variable_create(b->shader, nir_var_shader_temp,
         glsl_uvec4_type(), "trace_return_frame");
      compiler.register_frame_data = nir_variable_create(b->shader, nir_var_shader_temp,
         glsl_uint_type(), "trace_return_data");
   } else if (compiler.unified_calls) {
      compiler.return_target = nir_variable_create(b->shader, nir_var_shader_temp,
         glsl_uint_type(), "return_target");
   }
   compiler.raygen_pc = nir_variable_create(b->shader, nir_var_shader_temp,
                                            glsl_uint_type(), "raygen_pc");
   if (compiler.unified_calls)
      compiler.callable_pc = compiler.raygen_pc;
   compiler.raygen_resume = nir_variable_create(b->shader, nir_var_shader_temp,
                                                glsl_uint_type(), "raygen_resume");
   const struct glsl_type *argument_types[] = {
      glsl_uint64_t_type(), glsl_uint_type(), glsl_uint_type(),
      glsl_uint_type(), glsl_uint_type(), glsl_uint_type(),
      glsl_vec_type(3), glsl_float_type(), glsl_vec_type(3),
      glsl_float_type(), glsl_uint_type(),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(argument_types); ++i)
      compiler.trace_args[i] = nir_variable_create(b->shader, nir_var_shader_temp,
                                                    argument_types[i], "trace_arg");
#endif
   unsigned next_entry = 1;
   for (unsigned i = 0; i < pipeline->rt.stage_count; i++) {
      nir_shader *stage = pipeline->rt.stages[i]->nir;
      if (stage->info.stage != MESA_SHADER_CALLABLE
#ifdef VP_HACKRTCORE
          && stage->info.stage != MESA_SHADER_RAYGEN
          && !(compiler.unified_calls &&
               (stage->info.stage == MESA_SHADER_CLOSEST_HIT ||
                stage->info.stage == MESA_SHADER_MISS))
#endif
          )
         continue;
      struct lvp_callable_stage *callable = &compiler.callables[i];
#ifdef VP_HACKRTCORE
      /* Identical stage code has one dispatch target. SBT record addresses
       * remain per invocation, including when records share a shader. */
      struct blob code;
      blob_init(&code);
      nir_serialize(&code, stage, true);
      _mesa_sha1_compute(code.data, code.size, callable->code_sha1);
      blob_finish(&code);
      unsigned canonical = i;
      for (unsigned j = 0; j < i; ++j) {
         if (compiler.callables[j].stage &&
             !memcmp(callable->code_sha1, compiler.callables[j].code_sha1, 20)) {
            canonical = j;
            break;
         }
      }
      if (canonical != i) {
         for (unsigned j = 0; j < pipeline->rt.group_count; ++j)
            if (pipeline->rt.groups[j].recursive_index == i)
               pipeline->rt.groups[j].recursive_index = canonical;
         pipeline->rt.stage_stack_sizes[i] = pipeline->rt.stage_stack_sizes[canonical];
         continue;
      }
#endif
      callable->stage = nir_shader_clone(NULL, stage);
      /* Merge ordinary source-language returns before appending the shader
       * return; call suspension will be introduced by the common NIR pass. */
      NIR_PASS(_, callable->stage, nir_lower_returns);
      nir_builder cb = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(callable->stage)));
      nir_rt_return_amd(&cb);
      const nir_lower_shader_calls_options options = {
         .address_format = nir_address_format_32bit_offset,
         .stack_alignment = 16,
         .localized_loads = true,
#ifdef VP_HACKRTCORE
         .remat_merged_ray_inputs = !strcmp(merged, "recompute"),
#endif
      };
      lvp_prepare_continuation_predicates(callable->stage);
      /* Resolve each component before deciding continuation liveness. A vector
       * PHI can combine changing fields with identical constant components;
       * those constants must remain visible to dependency rematerialization. */
      NIR_PASS_V(callable->stage, nir_lower_phis_to_scalar, true);
      NIR_PASS_V(callable->stage, nir_copy_prop);
      NIR_PASS_V(callable->stage, nir_opt_remove_phis);
      NIR_PASS_V(callable->stage, nir_opt_constant_folding);
      NIR_PASS_V(callable->stage, nir_copy_prop);
      NIR_PASS_V(callable->stage, nir_opt_dce);
      callable->spill_base = callable->stage->scratch_size;
#ifdef VP_HACKRTCORE
      if (compiler.nested_traces &&
          (stage->info.stage == MESA_SHADER_CLOSEST_HIT || stage->info.stage == MESA_SHADER_MISS)) {
         NIR_PASS(_, callable->stage, lvp_preserve_parent_inputs);
         NIR_PASS(_, callable->stage, nir_opt_cse);
      }
      NIR_PASS(_, callable->stage, lvp_keep_ray_inputs);
      /* Keeping the original loop lets the SIMT join collect its exits.
       * Suspension advances returning lanes directly to their next trace. */
      if (stage->info.stage == MESA_SHADER_RAYGEN && callable->structured) {
         unsigned bytes = nir_preserve_trace_locals(callable->stage, &options);
         /* Ray generation entry points are mutually exclusive. Size the
          * private area for the largest frame, retaining per-stage sizes
          * for vkGetRayTracingShaderGroupStackSizeKHR. */
         if (bytes) {
            pipeline->rt.stage_stack_sizes[i] = ALIGN(callable->stage->scratch_size, 16) + bytes;
            trace_locals = MAX2(trace_locals, bytes);
         }
      }
      if (suspend_loops && callable->structured)
         lvp_suspend_trace_loops(callable->stage);
      if (!callable->structured)
#endif
         nir_lower_shader_calls(callable->stage, &options, &callable->resumes,
                                &callable->resume_count, callable->stage);
#ifdef VP_HACKRTCORE
      /* Stack packing gives each suspension its own layout. Retain the
       * largest frame, including calls made after a prior suspension. */
      if (compiler.nested_traces && stage->info.stage != MESA_SHADER_RAYGEN) {
         unsigned bytes = callable->stage->scratch_size;
         for (unsigned j = 0; j <= callable->resume_count; ++j) {
            nir_shader *part = j ? callable->resumes[j - 1] : callable->stage;
            nir_foreach_block(block, nir_shader_get_entrypoint(part)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                  if (in->intrinsic == nir_intrinsic_rt_trace_ray)
                     bytes = MAX2(bytes, nir_intrinsic_stack_size(in));
               }
            }
         }
         callable->stage->scratch_size = bytes;
      }
      if (compiler.return_target && !compiler.resume_uses_record) {
         for (unsigned j = 0; j < callable->resume_count; ++j) {
            nir_foreach_block(block, nir_shader_get_entrypoint(callable->resumes[j])) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_shader_record_ptr)
                     compiler.resume_uses_record = true;
               }
            }
         }
      }
      /* rt_trace_ray in a raygen continuation only stores trace_args, the resume
       * index and the pending traversal state. The outer dispatcher already joins
       * these lanes before consuming that state. Do not funnel them through another
       * set of call_argument variables: that creates a second argument bank and
       * additional return lowering without another shader dispatch. */
      if (stage->info.stage == MESA_SHADER_RAYGEN) {
         /* Initial raygen exits search loops through per-invocation returns.
          * Keep its terminal preparation before the dispatcher rendezvous. */
         for (unsigned j = 0; j < callable->resume_count; ++j)
            lvp_defer_terminal_regions(callable->resumes[j]);
      }
#endif
      callable->entry = next_entry;
      next_entry += 1 + callable->resume_count;
#ifdef VP_HACKRTCORE
      if (stage->info.stage == MESA_SHADER_RAYGEN) {
         /* Generic stack packing gives each suspension its own layout;
          * shader->scratch_size ends with the last suspension's size. All
          * continuation accesses must fit the shared persistent storage. */
         unsigned live_end = callable->spill_base;
         for (unsigned j = 0; j <= callable->resume_count; ++j) {
            nir_shader *part = j ? callable->resumes[j-1] : callable->stage;
            nir_foreach_block(block, nir_shader_get_entrypoint(part)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic) continue;
                  nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                  bool load = in->intrinsic == nir_intrinsic_load_scratch;
                  if (!load && in->intrinsic != nir_intrinsic_store_scratch) continue;
                  nir_src off = in->src[load ? 0 : 1];
                  if (!nir_src_is_const(off)) continue;
                  unsigned components = load ? in->def.num_components : in->src[0].ssa->num_components;
                  unsigned bits = load ? in->def.bit_size : in->src[0].ssa->bit_size;
                  live_end = MAX2(live_end, nir_src_as_uint(off) + components * bits / 8);
               }
            }
         }
         unsigned bytes = live_end - callable->spill_base;
         if (bytes)
            callable->live_registers = nir_variable_create(b->shader, nir_var_shader_temp,
               glsl_array_type(glsl_uint_type(), DIV_ROUND_UP(bytes, 4), 0), "raygen_live_registers");
         compiler.raygen_size = MAX2(compiler.raygen_size, callable->spill_base);
         continue;
      }
#endif
      unsigned header_size = LVP_CALL_FRAME_HEADER_SIZE;
#ifdef VP_HACKRTCORE
      if (compiler.register_frame)
         header_size = 0;
#endif
      pipeline->rt.stage_stack_sizes[i] = ALIGN(callable->stage->scratch_size, 16) + header_size;
      if (stage->info.stage == MESA_SHADER_CALLABLE)
         compiler.callable_size = MAX2(compiler.callable_size, pipeline->rt.stage_stack_sizes[i]);
   }

#ifdef VP_HACKRTCORE
   /* Reserve a target-state bit above this pipeline's continuation IDs.
    * Newly requested callables wait until the current shader wave drains. */
   if (compiler.unified_calls && has_callable)
      compiler.callable_deferred_tag = util_next_power_of_two(next_entry);
#endif

   nir_def *launch_id = nir_load_ray_launch_id(b);
   nir_def *launch_size = nir_load_ray_launch_size(b);
   nir_def *oob = nir_ige(b, nir_channel(b, launch_id, 0), nir_channel(b, launch_size, 0));
   oob = nir_ior(b, oob, nir_ige(b, nir_channel(b, launch_id, 1), nir_channel(b, launch_size, 1)));
   oob = nir_ior(b, oob, nir_ige(b, nir_channel(b, launch_id, 2), nir_channel(b, launch_size, 2)));

   nir_push_if(b, oob);
   nir_jump(b, nir_jump_return);
   nir_pop_if(b, NULL);

   nir_store_var(b, compiler.state.stack_ptr, nir_load_ray_tracing_stack_base_lvp(b), 0x1);

   struct lvp_sbt_entry raygen_entry = lvp_load_sbt_entry(
      b,
      NULL,
      offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, compiler.state.shader_record_ptr, raygen_entry.shader_record_ptr, 0x1);

#ifdef VP_HACKRTCORE
   /* Suspend raygen at trace calls so divergent lanes reach the common
    * dispatcher before traversal and before any continuation resumes. */
   nir_store_var(b, compiler.raygen_pc, nir_imm_int(b, UINT32_MAX), 1);
   nir_shader *single_raygen = NULL;
   unsigned raygen_groups = 0;
   for (uint32_t i = 0; i < pipeline->rt.group_count; ++i) {
      struct lvp_ray_tracing_group *group = pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;
      struct lvp_callable_stage *raygen = &compiler.callables[group->recursive_index];
      if (!raygen->stage || raygen->stage->info.stage != MESA_SHADER_RAYGEN)
         continue;
      single_raygen = raygen->stage;
      raygen_groups++;
   }
   if (raygen_groups == 1) {
      /* Raygen is the launch entry, not a continuation selected by the
       * dispatcher. Native hardware enters it directly and reduces only
       * pending continuation IDs after a suspension. */
      lvp_call_ray_tracing_stage(b, &compiler, single_raygen);
   } else {
   for (uint32_t i = 0; i < pipeline->rt.group_count; ++i) {
      struct lvp_ray_tracing_group *group = pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;
      struct lvp_callable_stage *raygen = &compiler.callables[group->recursive_index];
      if (!raygen->stage || raygen->stage->info.stage != MESA_SHADER_RAYGEN)
         continue;
      nir_push_if(b, nir_ieq_imm(b, raygen_entry.value, group->handle.index));
      nir_store_var(b, compiler.raygen_pc, nir_imm_int(b, raygen->entry), 1);
      nir_pop_if(b, NULL);
   }
   }
   nir_block *return_block = NULL;
   nir_push_loop(b);
   if (compiler.callable_deferred_tag) {
      nir_def *pc = nir_load_var(b, compiler.raygen_pc);
      nir_store_var(b, compiler.raygen_pc, nir_bcsel(b, nir_ult_imm(b, pc, UINT32_MAX - 2),
         nir_iand_imm(b, pc, ~compiler.callable_deferred_tag), pc), 1);
   }
   if (compiler.unified_calls) {
      nir_push_if(b, nir_ieq_imm(b, nir_load_var(b, compiler.raygen_pc), UINT32_MAX - 2));
      if (compiler.return_target)
         nir_store_var(b, compiler.raygen_pc, nir_load_var(b, compiler.return_target), 1);
      else
         return_block = nir_cursor_current_block(b->cursor);
      nir_pop_if(b, NULL);
   }
   /* Drain pending shader targets before traversal/termination processing.
    * Returned lanes keep their reason until the outer dispatcher normalizes
    * their continuation, matching the native two-level work loop. */
   nir_push_loop(b);
   nir_def *pc = nir_load_var(b, compiler.raygen_pc);
   nir_def *pending = nir_vote_any(b, 1, nir_ult_imm(b, pc, next_entry));
   nir_push_if(b, nir_inot(b, pending));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_def *selected = nir_reduce(b, pc, .reduction_op = nir_op_umin, .cluster_size = 0);
   /* Each selection names one target. Once it runs, return directly to the
    * dispatcher instead of testing every remaining continuation. */
   unsigned dispatch_branches = 0;
   if (compiler.unified_calls) {
      nir_push_if(b, nir_ieq_imm(b, selected, 0));
      nir_push_if(b, nir_ieq(b, pc, selected));
      lvp_callable_pop(b, &compiler);
      nir_pop_if(b, NULL);
      nir_push_else(b, NULL);
      dispatch_branches++;
   }
   for (unsigned i = 0; i < pipeline->rt.stage_count; ++i) {
      struct lvp_callable_stage *raygen = &compiler.callables[i];
      if (!raygen->stage ||
          (!compiler.unified_calls && raygen->stage->info.stage != MESA_SHADER_RAYGEN))
         continue;
      /* A single raygen entry was already executed before this loop. Only
       * suspension continuations can select it again; retaining the initial
       * shader here duplicates its entire CFG and live-state PHIs. */
      unsigned first = raygen_groups == 1 && raygen->stage->info.stage == MESA_SHADER_RAYGEN;
      for (unsigned j = first; j <= raygen->resume_count; ++j) {
         nir_push_if(b, nir_ieq_imm(b, selected, raygen->entry + j));
         nir_push_if(b, nir_ieq(b, pc, selected));
         lvp_call_ray_tracing_stage(b, &compiler,
                                   j ? raygen->resumes[j - 1] : raygen->stage);
         nir_pop_if(b, NULL);
         nir_push_else(b, NULL);
         dispatch_branches++;
      }
   }
   for (unsigned i = 0; i < dispatch_branches; ++i)
      nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
   pc = nir_load_var(b, compiler.raygen_pc);
   nir_push_if(b, nir_ieq_imm(b, pc, UINT32_MAX - 1));
   nir_def *args[11];
   for (unsigned i = 0; i < ARRAY_SIZE(args); ++i)
      args[i] = nir_load_var(b, compiler.trace_args[i]);
   nir_trace_ray(b, args[0], args[1], args[2], args[3], args[4], args[5],
                    args[6], args[7], args[8], args[9], args[10]);
   if (!compiler.unified_calls)
      nir_store_var(b, compiler.raygen_pc, nir_load_var(b, compiler.raygen_resume), 1);
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_vote_all(b, 1,
      nir_ieq_imm(b, nir_load_var(b, compiler.raygen_pc), UINT32_MAX)));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
#else
   for (uint32_t i = 0; i < pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;

      nir_shader *stage = pipeline->rt.stages[group->recursive_index]->nir;

      if (stage->info.stage != MESA_SHADER_RAYGEN)
         continue;

      nir_push_if(b, nir_ieq_imm(b, raygen_entry.value, group->handle.index));
      lvp_call_ray_tracing_stage(b, &compiler, stage);
      nir_pop_if(b, NULL);
   }

#endif

   nir_shader_instructions_pass(b->shader, lvp_lower_ray_tracing_instr, nir_metadata_none, &compiler);

#ifdef VP_HACKRTCORE
   compiler.structured = false; /* Driver code belongs to the common dispatcher. */
   if (return_block) {
      /* Driver frame addresses already include the current stack pointer.
       * Emit them after shader-relative scratch addresses have been lowered. */
      nir_cursor saved_cursor = b->cursor;
      b->cursor = nir_after_block_before_jump(return_block);
      lvp_restore_call_frame(b, &compiler);
      b->cursor = saved_cursor;
   }
#endif

   NIR_PASS(_, b->shader, nir_lower_returns);

#ifdef VP_HACKRTCORE
   /* The nested trace graph is already bounded by trace_depth. Inline
    * statically addressed stages before localizing shader temporaries so
    * values in the parent ray stay in SSA across the child call. Callable
    * frames and dynamically addressed stacks retain their own storage. */
   if (create_info->maxPipelineRayRecursionDepth <= 1 ||
       (!compiler.callable_size && !pipeline->rt.dynamic_stack_size)) {
      nir_foreach_function(func, b->shader) {
         if (!func->is_entrypoint)
            func->should_inline = true;
      }
      NIR_PASS(_, b->shader, nir_inline_functions);
      nir_remove_non_entrypoints(b->shader);
      NIR_PASS(_, b->shader, nir_opt_copy_prop_vars);
      lvp_shader_optimize(b->shader);
   }
#endif

#ifndef VP_HACKRTCORE
   const struct nir_lower_compute_system_values_options compute_system_values = {0};
   NIR_PASS(_, b->shader, nir_lower_compute_system_values, &compute_system_values);
#endif
   NIR_PASS(_, b->shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);

   lvp_shader_optimize(b->shader);

   NIR_PASS(_, b->shader, nir_lower_vars_to_explicit_types,
            nir_var_shader_temp,
            glsl_get_natural_size_align_bytes);

   NIR_PASS(_, b->shader, nir_lower_explicit_io, nir_var_shader_temp,
            nir_address_format_32bit_offset);

   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lvp_lower_ray_tracing_stack_base,
            nir_metadata_control_flow, NULL);

   pipeline->rt.stack_size =
      compiler.raygen_size +
      MIN2(create_info->maxPipelineRayRecursionDepth, 1) * MAX3(compiler.chit_size, compiler.miss_size, compiler.isec_size + compiler.ahit_size) +
      MAX2(0, (int)create_info->maxPipelineRayRecursionDepth - 1) * MAX2(compiler.chit_size, compiler.miss_size) + 2 * compiler.callable_size;
#ifdef VP_HACKRTCORE
   if (compiler.nested_traces) {
      /* One header per suspending caller. The last frame can hold a
       * terminal hit, miss, or an intersection / any-hit pair. */
      uint32_t depth = create_info->maxPipelineRayRecursionDepth;
      uint32_t size = MAX2(compiler.chit_size, compiler.miss_size);
      pipeline->rt.stack_size = ALIGN(compiler.raygen_size, 16) +
         depth * LVP_CALL_FRAME_HEADER_SIZE + MAX2(0, (int)depth - 1) * ALIGN(size, 16) +
         MAX2(size, compiler.isec_size + compiler.ahit_size);
   } else if (compiler.unified_calls && !compiler.register_frame) {
      pipeline->rt.stack_size += LVP_CALL_FRAME_HEADER_SIZE;
   }
#endif
   b->shader->scratch_size += pipeline->rt.stack_size;

   lvp_shader_optimize(b->shader);

#ifdef VP_HACKRTCORE
   /* Fully inlined shader-call data is private to this invocation. Recover
    * scalar variables so constant payload/attribute slots can remain in
    * registers; indirect state keeps ordinary private-memory semantics. */
   unsigned implementations = 0;
   bool scratch_private = true;
   nir_foreach_function_impl(impl, b->shader) {
      implementations++;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_scratch_base_ptr)
               scratch_private = false;
         }
      }
   }
   if (implementations == 1 && scratch_private && !pipeline->rt.dynamic_stack_size) {
      NIR_PASS(_, b->shader, nir_lower_scratch_to_var);
      lvp_shader_optimize(b->shader);
   }
   if (trace_locals) {
      unsigned scratch = b->shader->scratch_size;
      nir_lower_trace_locals(b->shader, trace_locals, 16);
      pipeline->rt.stack_size += b->shader->scratch_size - scratch;
      lvp_shader_optimize(b->shader);
   }
#endif

   struct lvp_shader *shader = &pipeline->shaders[MESA_SHADER_RAYGEN];
   lvp_shader_init(shader, b->shader);
#ifdef VP_HACKRTCORE
   shader->shader_cso = compile_ray_grid(pipeline, NULL);
#else
   shader->shader_cso = lvp_shader_compile(pipeline->device, shader, nir_shader_clone(NULL, shader->pipeline_nir->nir), false);
#endif

   util_dynarray_fini(&compiler.functions);
   for (unsigned i = 0; i < pipeline->rt.stage_count; i++)
      ralloc_free(compiler.callables[i].stage);
   free(compiler.callables);
}

static VkResult
lvp_create_ray_tracing_pipeline(VkDevice _device, const VkAllocationCallbacks *allocator,
                                const VkRayTracingPipelineCreateInfoKHR *create_info,
                                VkPipeline *out_pipeline)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   VK_FROM_HANDLE(lvp_pipeline_layout, layout, create_info->layout);

   VkResult result = VK_SUCCESS;

   struct lvp_pipeline *pipeline = vk_zalloc2(&device->vk.alloc, allocator, sizeof(struct lvp_pipeline), 8,
                                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pipeline)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   vk_object_base_init(&device->vk, &pipeline->base,
                       VK_OBJECT_TYPE_PIPELINE);

   vk_pipeline_layout_ref(&layout->vk);

   pipeline->device = device;
   pipeline->layout = layout;
   pipeline->type = LVP_PIPELINE_RAY_TRACING;
   pipeline->flags = vk_rt_pipeline_create_flags(create_info);

   pipeline->rt.stage_count = create_info->stageCount;
   pipeline->rt.group_count = create_info->groupCount;
   if (create_info->pDynamicState) {
      for (uint32_t i = 0; i < create_info->pDynamicState->dynamicStateCount; i++) {
         if (create_info->pDynamicState->pDynamicStates[i] ==
             VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR)
            pipeline->rt.dynamic_stack_size = true;
      }
   }
   if (create_info->pLibraryInfo) {
      for (uint32_t i = 0; i < create_info->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(lvp_pipeline, library, create_info->pLibraryInfo->pLibraries[i]);
         pipeline->rt.stage_count += library->rt.stage_count;
         pipeline->rt.group_count += library->rt.group_count;
      }
   }

   pipeline->rt.stages = calloc(pipeline->rt.stage_count, sizeof(struct lvp_pipeline_nir *));
   pipeline->rt.groups = calloc(pipeline->rt.group_count, sizeof(struct lvp_ray_tracing_group));
   if (!pipeline->rt.stages || !pipeline->rt.groups) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   result = lvp_compile_ray_tracing_stages(pipeline, create_info);
   if (result != VK_SUCCESS)
      goto fail;

   pipeline->rt.stage_stack_sizes = calloc(pipeline->rt.stage_count, sizeof(uint32_t));
   if (!pipeline->rt.stage_stack_sizes) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }
   for (unsigned i = 0; i < pipeline->rt.stage_count; i++)
      pipeline->rt.stage_stack_sizes[i] = pipeline->rt.stages[i]->nir->scratch_size;

   lvp_init_ray_tracing_groups(pipeline, create_info);

   if (!(pipeline->flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)) {
      lvp_compile_ray_tracing_pipeline(pipeline, create_info);
      if (!pipeline->shaders[MESA_SHADER_RAYGEN].shader_cso) {
         result = VK_ERROR_UNKNOWN;
         goto fail;
      }
   }

   *out_pipeline = lvp_pipeline_to_handle(pipeline);

   return VK_SUCCESS;

fail:
   lvp_pipeline_destroy(device, pipeline, false);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_CreateRayTracingPipelinesKHR(
   VkDevice device,
   VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      VkResult tmp_result = lvp_create_ray_tracing_pipeline(
         device, pAllocator, pCreateInfos + i, pPipelines + i);

      if (tmp_result != VK_SUCCESS) {
         result = tmp_result;
         pPipelines[i] = VK_NULL_HANDLE;

         if (vk_rt_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR)
            break;
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}


VKAPI_ATTR VkResult VKAPI_CALL
lvp_GetRayTracingShaderGroupHandlesKHR(
    VkDevice _device,
    VkPipeline _pipeline,
    uint32_t firstGroup,
    uint32_t groupCount,
    size_t dataSize,
    void *pData)
{
   VK_FROM_HANDLE(lvp_pipeline, pipeline, _pipeline);

   uint8_t *data = pData;
   memset(data, 0, dataSize);

   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(data + i * LVP_RAY_TRACING_GROUP_HANDLE_SIZE,
             pipeline->rt.groups + firstGroup + i,
             sizeof(struct lvp_ray_tracing_group_handle));
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice device,
   VkPipeline pipeline,
   uint32_t firstGroup,
   uint32_t groupCount,
   size_t dataSize,
   void *pData)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
lvp_GetRayTracingShaderGroupStackSizeKHR(
   VkDevice device,
   VkPipeline pipeline,
   uint32_t group,
   VkShaderGroupShaderKHR groupShader)
{
   VK_FROM_HANDLE(lvp_pipeline, rt_pipeline, pipeline);
   const struct lvp_ray_tracing_group *shader_group = rt_pipeline->rt.groups + group;
   uint32_t stage_index;
   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
      stage_index = shader_group->recursive_index;
      break;
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      stage_index = shader_group->recursive_index;
      break;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      stage_index = shader_group->ahit_index;
      break;
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      stage_index = shader_group->isec_index;
      break;
   default:
      unreachable("Invalid ray tracing shader group selection");
   }
   return rt_pipeline->rt.stage_stack_sizes[stage_index];
}
