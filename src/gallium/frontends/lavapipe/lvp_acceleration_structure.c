/*
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "lvp_acceleration_structure.h"
#include "lvp_entrypoints.h"

#include "bvh/vk_bvh.h"
#include "util/half_float.h"

#include <math.h>

static void
lvp_write_buffer_cp(VkCommandBuffer cmdbuf, VkDeviceAddress addr,
                    void *data, uint32_t size)
{
   VK_FROM_HANDLE(lvp_cmd_buffer, cmd_buffer, cmdbuf);

   struct vk_cmd_queue_entry *entry =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc, sizeof(struct vk_cmd_queue_entry),
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry)
      return;

   entry->type = LVP_CMD_WRITE_BUFFER_CP;

   struct lvp_cmd_write_buffer_cp *cmd =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc, sizeof(struct lvp_cmd_write_buffer_cp) + size,
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry) {
      vk_free(cmd_buffer->vk.cmd_queue.alloc, entry);
      return;
   }

   cmd->addr = addr;
   cmd->data = cmd + 1;
   cmd->size = size;

   memcpy(cmd->data, data, size);

   entry->driver_data = cmd;

   list_addtail(&entry->cmd_link, &cmd_buffer->vk.cmd_queue.cmds);
}

static void
lvp_flush_buffer_write_cp(VkCommandBuffer cmdbuf)
{
}

static void
lvp_cmd_dispatch_unaligned(VkCommandBuffer cmdbuf, uint32_t invocations_x,
                           uint32_t invocations_y, uint32_t invocations_z)
{
   VK_FROM_HANDLE(lvp_cmd_buffer, cmd_buffer, cmdbuf);

   struct vk_cmd_queue_entry *entry =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc, sizeof(struct vk_cmd_queue_entry),
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry)
      return;

   entry->type = LVP_CMD_DISPATCH_UNALIGNED;

   entry->u.dispatch.group_count_x = invocations_x;
   entry->u.dispatch.group_count_y = invocations_y;
   entry->u.dispatch.group_count_z = invocations_z;

   list_addtail(&entry->cmd_link, &cmd_buffer->vk.cmd_queue.cmds);
}

static void
lvp_cmd_fill_buffer_addr(VkCommandBuffer cmdbuf, VkDeviceAddress addr,
                         VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(lvp_cmd_buffer, cmd_buffer, cmdbuf);

   struct vk_cmd_queue_entry *entry =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc, sizeof(struct vk_cmd_queue_entry),
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry)
      return;

   entry->type = LVP_CMD_FILL_BUFFER_ADDR;

   struct lvp_cmd_fill_buffer_addr *cmd =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc, sizeof(struct lvp_cmd_write_buffer_cp),
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry) {
      vk_free(cmd_buffer->vk.cmd_queue.alloc, entry);
      return;
   }

   cmd->addr = addr;
   cmd->size = size;
   cmd->data = data;

   entry->driver_data = cmd;

   list_addtail(&entry->cmd_link, &cmd_buffer->vk.cmd_queue.cmds);
}

static uint32_t
ir_id_to_offset(uint32_t id)
{
   return id & (~3u);
}

static uint32_t
lvp_pack_sbt_offset_and_flags(uint32_t sbt_offset, VkGeometryInstanceFlagsKHR flags)
{
   uint32_t ret = sbt_offset;
   if (flags & VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR)
      ret |= LVP_INSTANCE_FORCE_OPAQUE;
   if (!(flags & VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR))
      ret |= LVP_INSTANCE_NO_FORCE_NOT_OPAQUE;
   if (flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR)
      ret |= LVP_INSTANCE_TRIANGLE_FACING_CULL_DISABLE;
   if (flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR)
      ret |= LVP_INSTANCE_TRIANGLE_FLIP_FACING;
   return ret;
}

static void
lvp_select_subtrees_to_flatten(const struct vk_ir_header *header, const struct vk_ir_box_node *ir_box_nodes,
                               const uint32_t *node_depth, const uint32_t *child_counts, uint32_t root_offset,
                               uint32_t index, uint32_t *subtrees, uint32_t *subtree_count)
{
   uint32_t depth = node_depth[header->ir_internal_node_count - index - 1];
   uint32_t available_depth = 23 - depth;
   uint32_t allowed_child_count = 1 << available_depth;
   uint32_t child_count = child_counts[index];
   bool flatten = child_count > allowed_child_count;

   const struct vk_ir_box_node *node = ir_box_nodes + index;

   bool has_internal_child = false;
   for (uint32_t child_index = 0; child_index < 2; child_index++) {
      if (node->children[child_index] == VK_BVH_INVALID_NODE)
         continue;

      uint32_t ir_child_offset = ir_id_to_offset(node->children[child_index]);
      if (ir_child_offset < root_offset)
         continue;

      if (!flatten) {
         uint32_t src_index = (ir_child_offset - root_offset) / sizeof(struct vk_ir_box_node);
         lvp_select_subtrees_to_flatten(header, ir_box_nodes, node_depth, child_counts, root_offset,
                                        src_index, subtrees, subtree_count);
      }

      has_internal_child = true;
   }

   if (flatten && has_internal_child)
      subtrees[(*subtree_count)++] = index;
}

static void
lvp_gather_subtree(const uint8_t *output, uint32_t offset, uint32_t *leaf_nodes,
                   vk_aabb *leaf_bounds, uint32_t *leaf_node_count, uint32_t *internal_nodes,
                   uint32_t *internal_node_count)
{
   const struct lvp_bvh_box_node *node = (void *)(output + offset);

   for (uint32_t child_index = 0; child_index < 2; child_index++) {
      if (node->children[child_index] == VK_BVH_INVALID_NODE)
         continue;

      uint32_t type = node->children[child_index] & 3;
      if (type == lvp_bvh_node_internal) {
         internal_nodes[*internal_node_count] = node->children[child_index];
         (*internal_node_count)++;

         uint32_t ir_child_offset = ir_id_to_offset(node->children[child_index]);
         lvp_gather_subtree(output, ir_child_offset, leaf_nodes, leaf_bounds,
                            leaf_node_count, internal_nodes, internal_node_count);
      } else {
         leaf_nodes[*leaf_node_count] = node->children[child_index];
         leaf_bounds[*leaf_node_count] = node->bounds[child_index];
         (*leaf_node_count)++;
      }
   }
}

static uint32_t
lvp_rebuild_subtree(const uint8_t *output, uint32_t *leaf_nodes, vk_aabb *leaf_bounds,
                    uint32_t *internal_nodes, uint32_t leaf_node_count, 
                    uint32_t *internal_node_index)
{
   uint32_t child_nodes[2];
   vk_aabb child_leaf_bounds[2];

   if (leaf_node_count < 2)
      return leaf_nodes[0];

   uint32_t node_id = internal_nodes[*internal_node_index];
   (*internal_node_index)++;

   uint32_t split_index = leaf_node_count / 2;

   child_leaf_bounds[0] = leaf_bounds[0];
   child_nodes[0] = lvp_rebuild_subtree(output, leaf_nodes, leaf_bounds, internal_nodes, split_index, internal_node_index);

   child_leaf_bounds[1] = leaf_bounds[split_index];
   child_nodes[1] = lvp_rebuild_subtree(output, leaf_nodes + split_index, leaf_bounds + split_index, internal_nodes,
                                        leaf_node_count - split_index, internal_node_index);

   struct lvp_bvh_box_node *node = (void *)(output + ir_id_to_offset(node_id));

   for (uint32_t i = 0; i < 2; i++) {
      node->children[i] = child_nodes[i];

      uint32_t type = child_nodes[i] & 3;
      if (type == lvp_bvh_node_internal) {
         const struct lvp_bvh_box_node *child_node =
            (void *)(output + ir_id_to_offset(child_nodes[i]));
         node->bounds[i].min.x = MIN2(child_node->bounds[0].min.x, child_node->bounds[1].min.x);
         node->bounds[i].min.y = MIN2(child_node->bounds[0].min.y, child_node->bounds[1].min.y);
         node->bounds[i].min.z = MIN2(child_node->bounds[0].min.z, child_node->bounds[1].min.z);
         node->bounds[i].max.x = MAX2(child_node->bounds[0].max.x, child_node->bounds[1].max.x);
         node->bounds[i].max.y = MAX2(child_node->bounds[0].max.y, child_node->bounds[1].max.y);
         node->bounds[i].max.z = MAX2(child_node->bounds[0].max.z, child_node->bounds[1].max.z);
      } else {
         node->bounds[i] = child_leaf_bounds[i];
      }
   }

   return node_id;
}

struct lvp_build_scratch {
   VkDeviceSize size;
   VkDeviceSize node_depth;
   VkDeviceSize child_counts;
   VkDeviceSize subtrees;
   VkDeviceSize leaf_nodes;
   VkDeviceSize leaf_bounds;
   VkDeviceSize internal_nodes;
};

static void
lvp_flatten_as(const struct vk_ir_header *header, const struct vk_ir_box_node *ir_box_nodes,
               uint32_t root_offset, uint8_t *output, uint8_t *ir,
               const struct lvp_build_scratch *scratch)
{
   const uint32_t *node_depth = (const void *)(ir + scratch->node_depth);
   uint32_t *child_counts = (void *)(ir + scratch->child_counts);
   uint32_t *subtrees = (void *)(ir + scratch->subtrees);
   uint32_t *leaf_nodes = (void *)(ir + scratch->leaf_nodes);
   vk_aabb *leaf_bounds = (void *)(ir + scratch->leaf_bounds);
   uint32_t *internal_nodes = (void *)(ir + scratch->internal_nodes);

   /* Iterate over the internal nodes in bottom-up order and
    * compute the the number child leafs for each internal node.
    */
   for (uint32_t i = 0; i < header->ir_internal_node_count; i++) {
      const struct vk_ir_box_node *ir_box = ir_box_nodes + i;
      child_counts[i] = 0;
      for (uint32_t child_index = 0; child_index < 2; child_index++) {
         if (ir_box->children[child_index] == VK_BVH_INVALID_NODE)
            continue;

         uint32_t ir_child_offset = ir_id_to_offset(ir_box->children[child_index]);
         if (ir_child_offset < root_offset) {
            child_counts[i]++;
         } else {
            uint32_t src_index = (ir_child_offset - root_offset) / sizeof(struct vk_ir_box_node);
            child_counts[i] += child_counts[src_index];
         }
      }
   }

   /* Select the subtrees that have to be rebuilt in order to
    * limit the BVH to a supported depth.
    */
   uint32_t subtree_count = 0;
   lvp_select_subtrees_to_flatten(header, ir_box_nodes, node_depth, child_counts,
                                 root_offset, header->ir_internal_node_count - 1,
                                 subtrees, &subtree_count);

   for (uint32_t i = 0; i < subtree_count; i++) {
      uint32_t offset = sizeof(struct lvp_bvh_header) +
         (header->ir_internal_node_count - 1 - subtrees[i]) * sizeof(struct lvp_bvh_box_node);

      internal_nodes[0] = offset | lvp_bvh_node_internal;

      uint32_t leaf_node_count = 0;
      uint32_t internal_node_count = 1;
      lvp_gather_subtree(output, offset, leaf_nodes, leaf_bounds, &leaf_node_count, internal_nodes, &internal_node_count);

      uint32_t internal_node_index = 0;
      lvp_rebuild_subtree(output, leaf_nodes, leaf_bounds, internal_nodes, leaf_node_count, &internal_node_index);
   }

}

static void
lvp_get_leaf_node_size(VkGeometryTypeKHR geometry_type, uint32_t *ir_leaf_node_size,
                       uint32_t *output_leaf_node_size)
{
   switch (geometry_type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      *ir_leaf_node_size = sizeof(struct vk_ir_triangle_node);
      *output_leaf_node_size = sizeof(struct lvp_bvh_triangle_node);
      break;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      *ir_leaf_node_size = sizeof(struct vk_ir_aabb_node);
      *output_leaf_node_size = sizeof(struct lvp_bvh_aabb_node);
      break;
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      *ir_leaf_node_size = sizeof(struct vk_ir_instance_node);
      *output_leaf_node_size = sizeof(struct lvp_bvh_instance_node);
      break;
   default:
      break;
   }
}

static struct lvp_build_scratch
lvp_get_build_scratch(VkGeometryTypeKHR geometry_type, uint32_t leaf_count)
{
   uint32_t ir_leaf_size = 0;
   uint32_t output_leaf_size = 0;
   lvp_get_leaf_node_size(geometry_type, &ir_leaf_size, &output_leaf_size);

   VkDeviceSize box_count = MAX2(leaf_count, 2) - 1;
   VkDeviceSize box_array_size = box_count * sizeof(uint32_t);
   struct lvp_build_scratch scratch;
   scratch.node_depth = align64((VkDeviceSize)leaf_count * ir_leaf_size +
                                box_count * sizeof(struct vk_ir_box_node), alignof(uint32_t));
   scratch.child_counts = scratch.node_depth + box_array_size;
   scratch.subtrees = scratch.child_counts + box_array_size;
   scratch.internal_nodes = scratch.subtrees + box_array_size;
   scratch.leaf_nodes = scratch.internal_nodes + box_array_size;
   scratch.leaf_bounds = align64(scratch.leaf_nodes + (VkDeviceSize)leaf_count * sizeof(uint32_t),
                                 alignof(vk_aabb));
   scratch.size = scratch.leaf_bounds + (VkDeviceSize)leaf_count * sizeof(vk_aabb);
   return scratch;
}

static void
lvp_encode_as(struct vk_acceleration_structure *dst, uint8_t *ir_bvh,
              const struct vk_ir_header *header, uint32_t leaf_count,
              VkGeometryTypeKHR geometry_type, const struct lvp_build_scratch *scratch)
{
   uint8_t *output = (void *)(uintptr_t)vk_acceleration_structure_get_va(dst);
   struct lvp_bvh_header *output_header = (void *)output;

   uint32_t ir_leaf_node_size = 0;
   uint32_t output_leaf_node_size = 0;
   lvp_get_leaf_node_size(geometry_type, &ir_leaf_node_size, &output_leaf_node_size);

   uint32_t root_offset = leaf_count * ir_leaf_node_size;
   const struct vk_ir_box_node *ir_box_nodes = (const void *)(ir_bvh + root_offset);

   output_header->bounds = ir_box_nodes[header->ir_internal_node_count - 1].base.aabb;

   if (geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR)
      output_header->instance_count = leaf_count;
   else
      output_header->instance_count = 0;

   output_header->leaf_nodes_offset = sizeof(struct lvp_bvh_header) + header->ir_internal_node_count * sizeof(struct lvp_bvh_box_node);

   output_header->serialization_size = sizeof(struct lvp_accel_struct_serialization_header) +
                                       sizeof(uint64_t) * output_header->instance_count + dst->size;

   for (uint32_t i = 0; i < header->active_leaf_count; i++) {
      const void *ir_leaf = ir_bvh + i * ir_leaf_node_size;
      void *output_leaf = output + output_header->leaf_nodes_offset + i * output_leaf_node_size;
      switch (geometry_type) {
      case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
         const struct vk_ir_triangle_node *ir_triangle = ir_leaf;
         struct lvp_bvh_triangle_node *output_triangle = output_leaf;
         memcpy(output_triangle->coords, ir_triangle->coords, sizeof(output_triangle->coords));
         output_triangle->primitive_id = ir_triangle->triangle_id;
         output_triangle->geometry_id_and_flags = ir_triangle->geometry_id_and_flags;
         break;
      }
      case VK_GEOMETRY_TYPE_AABBS_KHR: {
         const struct vk_ir_aabb_node *ir_aabb = ir_leaf;
         struct lvp_bvh_aabb_node *output_aabb = output_leaf;
         output_aabb->bounds = ir_aabb->base.aabb;
         output_aabb->primitive_id = ir_aabb->primitive_id;
         output_aabb->geometry_id_and_flags = ir_aabb->geometry_id_and_flags;
         break;
      }
      case VK_GEOMETRY_TYPE_INSTANCES_KHR: {
         const struct vk_ir_instance_node *ir_instance = ir_leaf;
         struct lvp_bvh_instance_node *output_instance = output_leaf;
         output_instance->bvh_ptr = ir_instance->base_ptr;
         output_instance->custom_instance_and_mask = ir_instance->custom_instance_and_mask;
         output_instance->sbt_offset_and_flags =
            lvp_pack_sbt_offset_and_flags(ir_instance->sbt_offset_and_flags & 0xFFFFFF,
                                          ir_instance->sbt_offset_and_flags >> 24);
         output_instance->instance_id = ir_instance->instance_id;
         output_instance->otw_matrix = ir_instance->otw_matrix;

         float transform[16], inv_transform[16];
         memcpy(transform, &ir_instance->otw_matrix.values, sizeof(ir_instance->otw_matrix.values));
         transform[12] = transform[13] = transform[14] = 0.0f;
         transform[15] = 1.0f;

         util_invert_mat4x4(inv_transform, transform);
         memcpy(output_instance->wto_matrix.values, inv_transform, sizeof(output_instance->wto_matrix.values));

         break;
      }
      default:
         break;
      }
   }

   uint32_t *node_depth = (void *)(ir_bvh + scratch->node_depth);
   node_depth[0] = 0;
   uint32_t max_node_depth = 0;

   for (uint32_t i = 0; i < header->ir_internal_node_count; i++) {
      const struct vk_ir_box_node *ir_box = ir_box_nodes + (header->ir_internal_node_count - i - 1);
      struct lvp_bvh_box_node *output_box =
         (void *)(output + sizeof(struct lvp_bvh_header) + i * sizeof(struct lvp_bvh_box_node));

      for (uint32_t child_index = 0; child_index < 2; child_index++) {
         if (ir_box->children[child_index] == VK_BVH_INVALID_NODE) {
            output_box->bounds[child_index] = (struct vk_aabb){
               .min.x = NAN,
               .min.y = NAN,
               .min.z = NAN,
               .max.x = NAN,
               .max.y = NAN,
               .max.z = NAN,
            };
            output_box->children[child_index] = LVP_BVH_INVALID_NODE;
            continue;
         }

         uint32_t ir_child_offset = ir_id_to_offset(ir_box->children[child_index]);
         const struct vk_ir_node *ir_child = (const void *)(ir_bvh + ir_child_offset);

         output_box->bounds[child_index] = ir_child->aabb;

         if (ir_child_offset < root_offset) {
            output_box->children[child_index] =
               output_header->leaf_nodes_offset + (ir_child_offset / ir_leaf_node_size) * output_leaf_node_size;
            switch (geometry_type) {
            case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
               output_box->children[child_index] |= lvp_bvh_node_triangle;
               break;
            case VK_GEOMETRY_TYPE_AABBS_KHR:
               output_box->children[child_index] |= lvp_bvh_node_aabb;
               break;
            case VK_GEOMETRY_TYPE_INSTANCES_KHR:
               output_box->children[child_index] |= lvp_bvh_node_instance;
               break;
            default:
               break;
            }
         } else {
            uint32_t src_index = (ir_child_offset - root_offset) / sizeof(struct vk_ir_box_node);
            uint32_t dst_index = header->ir_internal_node_count - src_index - 1;
            output_box->children[child_index] =
               sizeof(struct lvp_bvh_header) + dst_index * sizeof(struct lvp_bvh_box_node);
            output_box->children[child_index] |= lvp_bvh_node_internal;

            node_depth[dst_index] = node_depth[i] + 1;
            max_node_depth = MAX2(max_node_depth, node_depth[dst_index]);
         }
      }
   }

   /* The BVH exceeds the maximum depth supported by the traversal stack, 
    * flatten the offending parts of the tree.
    */
   if (max_node_depth >= 24)
      lvp_flatten_as(header, ir_box_nodes, root_offset, output, ir_bvh, scratch);
}

static_assert(sizeof(struct lvp_bvh_triangle_node) % 8 == 0, "lvp_bvh_triangle_node is not padded");
static_assert(sizeof(struct lvp_bvh_aabb_node) % 8 == 0, "lvp_bvh_aabb_node is not padded");
static_assert(sizeof(struct lvp_bvh_instance_node) % 8 == 0, "lvp_bvh_instance_node is not padded");
static_assert(sizeof(struct lvp_bvh_box_node) % 8 == 0, "lvp_bvh_box_node is not padded");

VKAPI_ATTR void VKAPI_CALL
lvp_GetAccelerationStructureBuildSizesKHR(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts, VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   VK_FROM_HANDLE(lvp_device, device, _device);

   uint32_t leaf_count = 0;
   for (uint32_t i = 0; i < pBuildInfo->geometryCount; i++)
      leaf_count += pMaxPrimitiveCounts[i];

   struct lvp_build_scratch scratch =
      lvp_get_build_scratch(vk_get_as_geometry_type(pBuildInfo), leaf_count);
   pSizeInfo->accelerationStructureSize =
      device->vk.as_build_ops->get_as_size(_device, pBuildInfo, leaf_count);
   pSizeInfo->buildScratchSize = scratch.size;
   pSizeInfo->updateScratchSize = scratch.size;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_WriteAccelerationStructuresPropertiesKHR(
   VkDevice _device, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures, VkQueryType queryType,
   size_t dataSize, void *pData, size_t stride)
{
   unreachable("Unimplemented");
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_BuildAccelerationStructuresKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   unreachable("Unimplemented");
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR void VKAPI_CALL
lvp_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice _device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   uint8_t uuid[VK_UUID_SIZE];
   lvp_device_get_cache_uuid(uuid);
   bool compat = memcmp(pVersionInfo->pVersionData, uuid, VK_UUID_SIZE) == 0;
   *pCompatibility = compat ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                            : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_CopyAccelerationStructureKHR(VkDevice _device, VkDeferredOperationKHR deferredOperation,
                                 const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   unreachable("Unimplemented");
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_CopyMemoryToAccelerationStructureKHR(VkDevice _device, VkDeferredOperationKHR deferredOperation,
                                         const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   unreachable("Unimplemented");
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_CopyAccelerationStructureToMemoryKHR(VkDevice _device, VkDeferredOperationKHR deferredOperation,
                                         const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   unreachable("Unimplemented");
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static VkDeviceSize
lvp_get_as_size(VkDevice device,
                const VkAccelerationStructureBuildGeometryInfoKHR *build_info,
                uint32_t leaf_count)
{
   uint32_t internal_node_count = MAX2(leaf_count, 2) - 1;
   uint32_t nodes_size = internal_node_count * sizeof(struct lvp_bvh_box_node);

   uint32_t ir_leaf_node_size = 0;
   uint32_t output_leaf_node_size = 0;
   lvp_get_leaf_node_size(vk_get_as_geometry_type(build_info), &ir_leaf_node_size, &output_leaf_node_size);

   nodes_size += leaf_count * output_leaf_node_size;

   nodes_size = util_align_npot(nodes_size, LVP_BVH_NODE_PREFETCH_SIZE);

   return sizeof(struct lvp_bvh_header) + nodes_size;
}

static const struct vk_acceleration_structure_build_ops accel_struct_ops = {
   .get_as_size = lvp_get_as_size,
};

VkResult
lvp_device_init_accel_struct_state(struct lvp_device *device)
{
   device->vk.as_build_ops = &accel_struct_ops;
   device->vk.write_buffer_cp = lvp_write_buffer_cp;
   device->vk.flush_buffer_write_cp = lvp_flush_buffer_write_cp;
   device->vk.cmd_dispatch_unaligned = lvp_cmd_dispatch_unaligned;
   device->vk.cmd_fill_buffer_addr = lvp_cmd_fill_buffer_addr;

   return VK_SUCCESS;
}

/* Host-side acceleration structure build.
 *
 * The vortexpipe RTU scene builder only consumes the leaves of the lavapipe
 * BVH and rebuilds the hierarchy itself, so running the common compute build
 * (leaf, morton, radix sort, PLOC/LBVH) on the simulated device is untimed
 * work whose topology is discarded.  The leaves are produced here with the
 * semantics of bvh/leaf.h (non-updateable variant) and joined by a balanced
 * hierarchy in primitive order; lvp_encode_as then writes the usual layout.
 */

static void
lvp_load_vertex(const uint8_t *ptr, uint32_t format, float vertex[4])
{
   vertex[0] = vertex[1] = vertex[2] = 0.0f;
   vertex[3] = 1.0f;

   uint32_t components = 3;
   switch (format) {
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R8G8_UNORM:
      components = 2;
      break;
   default:
      break;
   }

   for (uint32_t i = 0; i < components; i++) {
      switch (format) {
      case VK_FORMAT_R32G32_SFLOAT:
      case VK_FORMAT_R32G32B32_SFLOAT:
      case VK_FORMAT_R32G32B32A32_SFLOAT:
         vertex[i] = ((const float *)ptr)[i];
         break;
      case VK_FORMAT_R16G16_SFLOAT:
      case VK_FORMAT_R16G16B16_SFLOAT:
      case VK_FORMAT_R16G16B16A16_SFLOAT:
         vertex[i] = _mesa_half_to_float(((const uint16_t *)ptr)[i]);
         break;
      case VK_FORMAT_R16G16_SNORM:
      case VK_FORMAT_R16G16B16A16_SNORM:
         vertex[i] = MAX2(-1.0f, ((const int16_t *)ptr)[i] / (float)0x7FFF);
         break;
      case VK_FORMAT_R8G8_SNORM:
      case VK_FORMAT_R8G8B8A8_SNORM:
         vertex[i] = MAX2(-1.0f, ((const int8_t *)ptr)[i] / (float)0x7F);
         break;
      case VK_FORMAT_R16G16_UNORM:
      case VK_FORMAT_R16G16B16A16_UNORM:
         vertex[i] = ((const uint16_t *)ptr)[i] / (float)0xFFFF;
         break;
      case VK_FORMAT_R8G8_UNORM:
      case VK_FORMAT_R8G8B8A8_UNORM:
         vertex[i] = ptr[i] / (float)0xFF;
         break;
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
         vertex[i] = (float)((*(const uint32_t *)ptr >> (10 * i)) & 0x3FF) / 0x3FF;
         break;
      default:
         break;
      }
   }
}

static bool
lvp_build_triangle_leaf(const struct vk_bvh_geometry_data *geom, uint32_t global_id,
                        struct vk_ir_triangle_node *node)
{
   const uint8_t *indices = (const void *)(uintptr_t)geom->indices;
   const uint8_t *vertices = (const void *)(uintptr_t)geom->data;
   uint32_t index_base = global_id * 3;

   float vertex[3][4];
   for (uint32_t i = 0; i < 3; i++) {
      uint32_t index;
      switch (geom->index_format) {
      case VK_INDEX_TYPE_UINT16:
         index = ((const uint16_t *)indices)[index_base + i];
         break;
      case VK_INDEX_TYPE_UINT32:
         index = ((const uint32_t *)indices)[index_base + i];
         break;
      case VK_INDEX_TYPE_UINT8_EXT:
         index = indices[index_base + i];
         break;
      default:
         index = index_base + i;
         break;
      }
      lvp_load_vertex(vertices + (uint64_t)index * geom->stride, geom->vertex_format, vertex[i]);
   }

   /* A triangle with a NaN first component in any vertex is inactive. */
   if (isnan(vertex[0][0]) || isnan(vertex[1][0]) || isnan(vertex[2][0]))
      return false;

   if (geom->transform) {
      const float *transform = (const void *)(uintptr_t)geom->transform;
      for (uint32_t i = 0; i < 3; i++) {
         float transformed[3];
         for (uint32_t row = 0; row < 3; row++) {
            transformed[row] = 0.0f;
            for (uint32_t col = 0; col < 4; col++)
               transformed[row] += transform[col + row * 4] * vertex[i][col];
         }
         memcpy(vertex[i], transformed, sizeof(transformed));
      }
   }

   float *min = &node->base.aabb.min.x;
   float *max = &node->base.aabb.max.x;
   for (uint32_t comp = 0; comp < 3; comp++) {
      min[comp] = INFINITY;
      max[comp] = -INFINITY;
   }
   for (uint32_t coord = 0; coord < 3; coord++) {
      for (uint32_t comp = 0; comp < 3; comp++) {
         node->coords[coord][comp] = vertex[coord][comp];
         min[comp] = fminf(min[comp], vertex[coord][comp]);
         max[comp] = fmaxf(max[comp], vertex[coord][comp]);
      }
   }

   node->triangle_id = global_id;
   node->geometry_id_and_flags = geom->geometry_id;
   node->id = 9;
   return true;
}

static bool
lvp_build_aabb_leaf(const struct vk_bvh_geometry_data *geom, uint32_t global_id,
                    struct vk_ir_aabb_node *node)
{
   const float *src = (const void *)(uintptr_t)(geom->data + (uint64_t)global_id * geom->stride);

   /* An AABB with a NaN minimum X is inactive. */
   if (isnan(src[0]))
      return false;

   memcpy(&node->base.aabb, src, sizeof(node->base.aabb));
   node->primitive_id = global_id;
   node->geometry_id_and_flags = geom->geometry_id;
   return true;
}

static bool
lvp_build_instance_leaf(const struct vk_bvh_geometry_data *geom, uint32_t global_id,
                        struct vk_ir_instance_node *node)
{
   const uint8_t *src = (const void *)(uintptr_t)(geom->data + (uint64_t)global_id * geom->stride);
   /* arrayOfPointers */
   if (geom->stride == 8)
      src = (const void *)(uintptr_t)*(const uint64_t *)src;

   struct {
      float transform[3][4];
      uint32_t custom_instance_and_mask;
      uint32_t sbt_offset_and_flags;
      uint64_t acceleration_structure_reference;
   } instance;
   static_assert(sizeof(instance) == sizeof(VkAccelerationStructureInstanceKHR),
                 "instance layout mismatch");
   memcpy(&instance, src, sizeof(instance));

   /* Null acceleration structures and zero masks are skipped as inactive. */
   if (instance.acceleration_structure_reference == 0 || instance.custom_instance_and_mask < (1u << 24u))
      return false;

   const struct lvp_bvh_header *blas =
      (const void *)(uintptr_t)instance.acceleration_structure_reference;
   const float *blas_min = &blas->bounds.min.x;
   const float *blas_max = &blas->bounds.max.x;
   float *min = &node->base.aabb.min.x;
   float *max = &node->base.aabb.max.x;
   for (uint32_t comp = 0; comp < 3; comp++) {
      min[comp] = max[comp] = instance.transform[comp][3];
      for (uint32_t col = 0; col < 3; col++) {
         float a = instance.transform[comp][col] * blas_min[col];
         float b = instance.transform[comp][col] * blas_max[col];
         min[comp] += fminf(a, b);
         max[comp] += fmaxf(a, b);
      }
   }

   node->base_ptr = instance.acceleration_structure_reference;
   memcpy(node->otw_matrix.values, instance.transform, sizeof(node->otw_matrix.values));
   node->custom_instance_and_mask = instance.custom_instance_and_mask;
   node->sbt_offset_and_flags = instance.sbt_offset_and_flags;
   node->instance_id = global_id;
   return true;
}

struct lvp_host_bvh {
   uint8_t *ir;
   uint32_t leaf_size;
   uint32_t leaf_type;
   struct vk_ir_box_node *boxes;
   uint32_t box_count;
};

static uint32_t
lvp_host_bvh_build_range(struct lvp_host_bvh *bvh, uint32_t begin, uint32_t end)
{
   if (end - begin == 1)
      return begin * bvh->leaf_size | bvh->leaf_type;

   uint32_t middle = begin + (end - begin) / 2;
   uint32_t children[2] = {
      lvp_host_bvh_build_range(bvh, begin, middle),
      lvp_host_bvh_build_range(bvh, middle, end),
   };

   /* Children are emitted first, so the root ends up last as lvp_encode_as expects. */
   uint32_t index = bvh->box_count++;
   struct vk_ir_box_node *box = &bvh->boxes[index];
   box->children[0] = children[0];
   box->children[1] = children[1];
   box->bvh_offset = VK_UNKNOWN_BVH_OFFSET;

   const struct vk_aabb *a = &((const struct vk_ir_node *)(bvh->ir + ir_id_to_offset(children[0])))->aabb;
   const struct vk_aabb *b = &((const struct vk_ir_node *)(bvh->ir + ir_id_to_offset(children[1])))->aabb;
   box->base.aabb.min.x = fminf(a->min.x, b->min.x);
   box->base.aabb.min.y = fminf(a->min.y, b->min.y);
   box->base.aabb.min.z = fminf(a->min.z, b->min.z);
   box->base.aabb.max.x = fmaxf(a->max.x, b->max.x);
   box->base.aabb.max.y = fmaxf(a->max.y, b->max.y);
   box->base.aabb.max.z = fmaxf(a->max.z, b->max.z);

   return (uint32_t)((uint8_t *)box - bvh->ir) | vk_ir_node_internal;
}

void
lvp_build_as(const struct lvp_cmd_build_as *build)
{
   uint32_t ir_leaf_size = 0;
   uint32_t output_leaf_size = 0;
   lvp_get_leaf_node_size(build->geometry_type, &ir_leaf_size, &output_leaf_size);

   uint8_t *ir = (void *)(uintptr_t)build->scratch;
   struct lvp_build_scratch scratch = lvp_get_build_scratch(build->geometry_type, build->leaf_count);

   /* Active leaves are stored compactly in primitive order. */
   uint32_t active = 0;
   for (uint32_t g = 0; g < build->geometry_count; g++) {
      const struct lvp_build_geometry *geometry = &build->geometries[g];
      for (uint32_t id = 0; id < geometry->primitive_count; id++) {
         void *leaf = ir + (size_t)active * ir_leaf_size;
         bool is_active = false;
         switch (build->geometry_type) {
         case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
            is_active = lvp_build_triangle_leaf(&geometry->data, id, leaf);
            break;
         case VK_GEOMETRY_TYPE_AABBS_KHR:
            is_active = lvp_build_aabb_leaf(&geometry->data, id, leaf);
            break;
         case VK_GEOMETRY_TYPE_INSTANCES_KHR:
            is_active = lvp_build_instance_leaf(&geometry->data, id, leaf);
            break;
         default:
            break;
         }
         active += is_active;
      }
   }

   struct lvp_host_bvh bvh = {
      .ir = ir,
      .leaf_size = ir_leaf_size,
      .boxes = (void *)(ir + (size_t)active * ir_leaf_size),
   };
   switch (build->geometry_type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      bvh.leaf_type = vk_ir_node_triangle;
      break;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      bvh.leaf_type = vk_ir_node_aabb;
      break;
   default:
      bvh.leaf_type = vk_ir_node_instance;
      break;
   }

   if (active < 2) {
      /* A single root box holds the only leaf, if any. */
      struct vk_ir_box_node *root = &bvh.boxes[0];
      root->children[0] = VK_BVH_INVALID_NODE;
      root->children[1] = VK_BVH_INVALID_NODE;
      root->bvh_offset = VK_UNKNOWN_BVH_OFFSET;
      root->base.aabb = (struct vk_aabb){
         .min = {INFINITY, INFINITY, INFINITY},
         .max = {-INFINITY, -INFINITY, -INFINITY},
      };
      if (active == 1) {
         root->children[0] = bvh.leaf_type;
         root->base.aabb = ((const struct vk_ir_node *)ir)->aabb;
      }
      bvh.box_count = 1;
   } else {
      lvp_host_bvh_build_range(&bvh, 0, active);
   }

   struct vk_ir_header header = {
      .active_leaf_count = active,
      .ir_internal_node_count = bvh.box_count,
   };
   lvp_encode_as(build->dst, ir, &header, active, build->geometry_type, &scratch);
   struct lvp_bvh_header *encoded = (void *)(uintptr_t)vk_acceleration_structure_get_va(build->dst);
   encoded->build_flags = build->flags;
}

static void
lvp_enqueue_build_as(VkCommandBuffer commandBuffer,
                     const VkAccelerationStructureBuildGeometryInfoKHR *info,
                     const VkAccelerationStructureBuildRangeInfoKHR *ranges)
{
   VK_FROM_HANDLE(lvp_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);

   struct vk_cmd_queue_entry *entry =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc, sizeof(struct vk_cmd_queue_entry),
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry) {
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   struct lvp_cmd_build_as *cmd =
      vk_zalloc(cmd_buffer->vk.cmd_queue.alloc,
                sizeof(struct lvp_cmd_build_as) + info->geometryCount * sizeof(struct lvp_build_geometry),
                8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd) {
      vk_free(cmd_buffer->vk.cmd_queue.alloc, entry);
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   cmd->dst = dst;
   cmd->flags = info->flags;
   cmd->scratch = info->scratchData.deviceAddress;
   cmd->geometry_type = vk_get_as_geometry_type(info);
   cmd->geometry_count = info->geometryCount;

   uint32_t first_id = 0;
   for (uint32_t j = 0; j < info->geometryCount; j++) {
      const VkAccelerationStructureGeometryKHR *geometry =
         info->pGeometries ? &info->pGeometries[j] : info->ppGeometries[j];
      cmd->geometries[j].primitive_count = ranges[j].primitiveCount;
      if (ranges[j].primitiveCount) {
         cmd->geometries[j].data = vk_fill_geometry_data(info->type, first_id, j, geometry, &ranges[j]);
         if ((geometry->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
              geometry->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) &&
             (geometry->flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR))
            cmd->geometries[j].data.geometry_id |= LVP_GEOMETRY_NO_DUPLICATE_ANY_HIT;
      }
      first_id += ranges[j].primitiveCount;
   }
   cmd->leaf_count = first_id;

   entry->type = LVP_CMD_BUILD_AS;
   entry->driver_data = cmd;
   list_addtail(&entry->cmd_link, &cmd_buffer->vk.cmd_queue.cmds);
}

VKAPI_ATTR void VKAPI_CALL
lvp_CmdBuildAccelerationStructuresKHR(VkCommandBuffer commandBuffer, uint32_t infoCount,
                                      const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                                      const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   /* Updates are performed as full rebuilds. */
   for (uint32_t i = 0; i < infoCount; i++)
      lvp_enqueue_build_as(commandBuffer, &pInfos[i], ppBuildRangeInfos[i]);
}
