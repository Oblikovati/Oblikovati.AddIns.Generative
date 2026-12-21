/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_internal.h"
#include <stdlib.h>
#include <string.h>

static VkDeviceSize alignUp4(VkDeviceSize sz) {
    if (sz < 16) sz = 16;
    return (sz + 3u) & ~(VkDeviceSize)3u;
}

static void releaseSsboSlot(VkGenDevice *dev, int idx) {
    SsboSlot *slot = &dev->buffers[idx];
    if (!slot->allocated) return;
    if (slot->buffer) vkDestroyBuffer(dev->device, slot->buffer, NULL);
    if (slot->memory) vkFreeMemory(dev->device, slot->memory, NULL);
    if (dev->liveSsboBytes >= slot->allocBytes) dev->liveSsboBytes -= slot->allocBytes;
    memset(slot, 0, sizeof(*slot));
}

void vkgen_trim_idle_buffers(VkGenDevice *dev) {
    if (!dev || dev->device == VK_NULL_HANDLE) return;
    vkQueueWaitIdle(dev->queue);
    for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
        if (dev->buffers[i].allocated && !dev->buffers[i].inUse) {
            releaseSsboSlot(dev, i);
        }
    }
}

static int findPooledOrFreeSlot(VkGenDevice *dev, VkDeviceSize aligned, int *freeSlotOut) {
    int bestSlot = -1;
    VkDeviceSize bestCap = ~(VkDeviceSize)0;
    *freeSlotOut = -1;
    for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
        if (dev->buffers[i].allocated && !dev->buffers[i].inUse &&
            dev->buffers[i].capacity >= aligned && dev->buffers[i].capacity < bestCap) {
            bestCap = dev->buffers[i].capacity;
            bestSlot = i;
        }
        if (!dev->buffers[i].allocated && *freeSlotOut < 0) *freeSlotOut = i;
    }
    return bestSlot;
}

static int evictOneIdleSlot(VkGenDevice *dev) {
    vkQueueWaitIdle(dev->queue);
    for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
        if (dev->buffers[i].allocated && !dev->buffers[i].inUse) {
            releaseSsboSlot(dev, i);
            return i;
        }
    }
    return -1;
}

static void commitSsboSlot(VkGenDevice *dev, SsboSlot *slot, VkDeviceSize aligned, VkDeviceSize allocBytes) {
    slot->capacity = aligned;
    slot->allocBytes = allocBytes;
    slot->allocated = 1;
    slot->inUse = 1;
    dev->liveSsboBytes += allocBytes;
    vkgen_update_peak_vram(dev);
}

static int bindSsboDeviceMemory(VkGenDevice *dev, SsboSlot *slot, VkDeviceSize aligned, char **errOut) {
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, slot->buffer, &req);
    uint32_t memType = 0;
    if (!vkgen_find_memory_type(dev->physicalDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memType)) {
        *errOut = vkgen_dup_err("no DEVICE_LOCAL memory (typeBits=0x%x; expected >= 1 matching heap)", req.memoryTypeBits);
        return 0;
    }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, memType};
    VkResult r = vkAllocateMemory(dev->device, &mai, NULL, &slot->memory);
    if (r == VK_SUCCESS) r = vkBindBufferMemory(dev->device, slot->buffer, slot->memory, 0);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkAllocate/BindBufferMemory(SSBO %llu B) failed (VkResult=%d; expected VK_SUCCESS=0)", (unsigned long long)req.size, (int)r);
        return 0;
    }
    commitSsboSlot(dev, slot, aligned, req.size);
    return 1;
}

static int allocateDeviceSsbo(VkGenDevice *dev, int slotIdx, VkDeviceSize aligned, char **errOut) {
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, aligned,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    SsboSlot *slot = &dev->buffers[slotIdx];
    VkResult r = vkCreateBuffer(dev->device, &bci, NULL, &slot->buffer);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateBuffer(SSBO %llu B) failed (VkResult=%d; expected VK_SUCCESS=0)", (unsigned long long)aligned, (int)r);
        return 0;
    }
    if (!bindSsboDeviceMemory(dev, slot, aligned, errOut)) {
        if (slot->memory) vkFreeMemory(dev->device, slot->memory, NULL);
        vkDestroyBuffer(dev->device, slot->buffer, NULL);
        memset(slot, 0, sizeof(*slot));
        return 0;
    }
    return 1;
}

int32_t vkgen_alloc_buffer(VkGenDevice *dev, uint64_t byteSize, char **errOut) {
    if (!dev) {
        *errOut = vkgen_dup_err("vkgen_alloc_buffer: got NULL device (expected initialized VkGenDevice*)");
        return -1;
    }
    VkDeviceSize aligned = alignUp4((VkDeviceSize)byteSize);
    int freeSlot = -1;
    int bestSlot = findPooledOrFreeSlot(dev, aligned, &freeSlot);
    if (bestSlot >= 0) {
        dev->buffers[bestSlot].inUse = 1;
        return bestSlot;
    }
    if (freeSlot < 0) freeSlot = evictOneIdleSlot(dev);
    if (freeSlot < 0) {
        *errOut = vkgen_dup_err("SSBO pool exhausted (active=%d; expected < %d)", OBK_VK_MAX_BUFFERS, OBK_VK_MAX_BUFFERS);
        return -1;
    }
    return allocateDeviceSsbo(dev, freeSlot, aligned, errOut) ? freeSlot : -1;
}

int32_t vkgen_free_buffer(VkGenDevice *dev, int32_t bufferId, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].allocated) {
        *errOut = vkgen_dup_err("vkgen_free_buffer: invalid bufferId=%d (expected 0..%d)", bufferId, OBK_VK_MAX_BUFFERS - 1);
        return -1;
    }
    dev->buffers[bufferId].inUse = 0;
    return 0;
}

int32_t vkgen_zero_buffer(VkGenDevice *dev, int32_t bufferId, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_zero_buffer: invalid bufferId=%d (expected active SSBO)", bufferId);
        return -1;
    }
    VkDeviceSize sz = (byteSize == 0) ? dev->buffers[bufferId].capacity : alignUp4((VkDeviceSize)byteSize);
    if (sz > dev->buffers[bufferId].capacity) sz = dev->buffers[bufferId].capacity;
    VkCommandBuffer cmd;
    if (!vkgen_begin_single_cmd(dev, &cmd, errOut)) return -1;
    vkCmdFillBuffer(cmd, dev->buffers[bufferId].buffer, 0, sz, 0);
    vkgen_record_barrier2(cmd);
    return vkgen_end_wait_cmd(dev, cmd, errOut) ? 0 : -1;
}

static VkDescriptorSetLayout getOrCreateSetLayout(VkGenDevice *dev, uint32_t bindingCount, char **errOut) {
    if (bindingCount > OBK_VK_MAX_BINDINGS) {
        *errOut = vkgen_dup_err("bindingCount %u > OBK_VK_MAX_BINDINGS (%d)", bindingCount, OBK_VK_MAX_BINDINGS);
        return VK_NULL_HANDLE;
    }
    if (dev->layoutCache[bindingCount].layout != VK_NULL_HANDLE) return dev->layoutCache[bindingCount].layout;
    VkDescriptorSetLayoutBinding bindings[OBK_VK_MAX_BINDINGS];
    for (uint32_t i = 0; i < bindingCount; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    }
    VkDescriptorSetLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, bindingCount, bindings};
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkResult r = vkCreateDescriptorSetLayout(dev->device, &ci, NULL, &layout);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateDescriptorSetLayout(bindings=%u) failed (VkResult=%d; expected VK_SUCCESS=0)", bindingCount, (int)r);
        return VK_NULL_HANDLE;
    }
    dev->layoutCache[bindingCount].bindingCount = bindingCount;
    dev->layoutCache[bindingCount].layout = layout;
    return layout;
}

static int findFreePipelineSlot(const VkGenDevice *dev) {
    for (int i = 0; i < OBK_VK_MAX_PIPELINES; i++) {
        if (!dev->pipelines[i].active) return i;
    }
    return -1;
}

static int compileShaderPipeline(VkGenDevice *dev, const uint32_t *spv, size_t spvWords,
                                 PipelineSlot *dst, char **errOut) {
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spvWords * 4, spv};
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev->device, &smci, NULL, &mod);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateShaderModule(words=%zu) failed (VkResult=%d; expected VK_SUCCESS=0)", spvWords, (int)r);
        return 0;
    }
    VkComputePipelineCreateInfo pci;
    memset(&pci, 0, sizeof(pci));
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", NULL};
    pci.layout = dst->pipeLayout;
    r = vkCreateComputePipelines(dev->device, VK_NULL_HANDLE, 1, &pci, NULL, &dst->pipeline);
    vkDestroyShaderModule(dev->device, mod, NULL);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateComputePipelines failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
    }
    return r == VK_SUCCESS;
}

static int buildComputePipeline(VkGenDevice *dev, VkDescriptorSetLayout setLayout, uint32_t pushBytes,
                                const uint32_t *spv, size_t spvWords, PipelineSlot *dst, char **errOut) {
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &setLayout,
                                       pushBytes > 0 ? 1u : 0u, pushBytes > 0 ? &pcr : NULL};
    VkResult r = vkCreatePipelineLayout(dev->device, &plci, NULL, &dst->pipeLayout);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreatePipelineLayout(pushBytes=%u) failed (VkResult=%d; expected VK_SUCCESS=0)", pushBytes, (int)r);
        return 0;
    }
    if (!compileShaderPipeline(dev, spv, spvWords, dst, errOut)) {
        vkDestroyPipelineLayout(dev->device, dst->pipeLayout, NULL);
        dst->pipeLayout = VK_NULL_HANDLE;
        return 0;
    }
    return 1;
}

int32_t vkgen_create_pipeline(VkGenDevice *dev, uint32_t bindingCount, uint32_t pushConstantBytes,
                              const uint32_t *spv, size_t spvWords, char **errOut) {
    if (!dev || !spv || spvWords == 0 || pushConstantBytes > OBK_VK_MAX_PUSH_BYTES) {
        *errOut = vkgen_dup_err("vkgen_create_pipeline: invalid args (spvWords=%zu pushBytes=%u; expected words>0 and pushBytes<=%d)",
                                spvWords, pushConstantBytes, OBK_VK_MAX_PUSH_BYTES);
        return -1;
    }
    int slotIdx = findFreePipelineSlot(dev);
    if (slotIdx < 0) {
        *errOut = vkgen_dup_err("pipeline slots exhausted (max=%d; expected < %d)", OBK_VK_MAX_PIPELINES, OBK_VK_MAX_PIPELINES);
        return -1;
    }
    VkDescriptorSetLayout setLayout = getOrCreateSetLayout(dev, bindingCount, errOut);
    if (setLayout == VK_NULL_HANDLE) return -1;
    PipelineSlot *dst = &dev->pipelines[slotIdx];
    if (!buildComputePipeline(dev, setLayout, pushConstantBytes, spv, spvWords, dst, errOut)) return -1;
    dst->setLayout = setLayout;
    dst->bindingCount = bindingCount;
    dst->pushBytes = pushConstantBytes;
    dst->active = 1;
    return slotIdx;
}

static int bindOpDescriptorSet(VkGenDevice *dev, const VkGenDispatchOp *op, const PipelineSlot *ps,
                               VkDescriptorSet *dsetOut, char **errOut) {
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dev->descPool, 1, &ps->setLayout};
    VkResult r = vkAllocateDescriptorSets(dev->device, &dsai, dsetOut);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkAllocateDescriptorSets failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkDescriptorBufferInfo bInfos[OBK_VK_MAX_BINDINGS];
    VkWriteDescriptorSet writes[OBK_VK_MAX_BINDINGS];
    for (int32_t b = 0; b < op->bindingCount; b++) {
        int32_t bid = op->bufferIds[b];
        if (bid < 0 || bid >= OBK_VK_MAX_BUFFERS || !dev->buffers[bid].inUse) {
            *errOut = vkgen_dup_err("invalid bufferId=%d at binding %d (expected active SSBO 0..%d)", bid, b, OBK_VK_MAX_BUFFERS - 1);
            return 0;
        }
        bInfos[b] = (VkDescriptorBufferInfo){dev->buffers[bid].buffer, 0, VK_WHOLE_SIZE};
        writes[b] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, *dsetOut, (uint32_t)b, 0, 1,
                                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bInfos[b], NULL};
    }
    if (op->bindingCount > 0) vkUpdateDescriptorSets(dev->device, (uint32_t)op->bindingCount, writes, 0, NULL);
    return 1;
}

static void recordPushAndDispatch(VkCommandBuffer cmd, const PipelineSlot *ps, const VkGenDispatchOp *op) {
    if (ps->pushBytes > 0) {
        uint8_t padded[OBK_VK_MAX_PUSH_BYTES] = {0};
        memcpy(padded, op->pushConstants, op->pushBytes < ps->pushBytes ? op->pushBytes : ps->pushBytes);
        vkCmdPushConstants(cmd, ps->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, ps->pushBytes, padded);
    }
    vkCmdDispatch(cmd, op->groupX > 0 ? op->groupX : 1, op->groupY > 0 ? op->groupY : 1, op->groupZ > 0 ? op->groupZ : 1);
    vkgen_record_barrier2(cmd);
}

static int recordSingleDispatchOp(VkGenDevice *dev, VkCommandBuffer cmd, const VkGenDispatchOp *op, char **errOut) {
    if (op->pipelineId < 0 || op->pipelineId >= OBK_VK_MAX_PIPELINES || !dev->pipelines[op->pipelineId].active) {
        *errOut = vkgen_dup_err("invalid pipelineId=%d (expected active slot 0..%d)", op->pipelineId, OBK_VK_MAX_PIPELINES - 1);
        return 0;
    }
    const PipelineSlot *ps = &dev->pipelines[op->pipelineId];
    if ((uint32_t)op->bindingCount != ps->bindingCount) {
        *errOut = vkgen_dup_err("pipeline %d got %d bindings (expected %u)", op->pipelineId, op->bindingCount, ps->bindingCount);
        return 0;
    }
    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (!bindOpDescriptorSet(dev, op, ps, &dset, errOut)) return 0;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ps->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ps->pipeLayout, 0, 1, &dset, 0, NULL);
    recordPushAndDispatch(cmd, ps, op);
    return 1;
}

static int submitDispatchSlice(VkGenDevice *dev, const VkGenDispatchOp *ops, int32_t start, int32_t end, char **errOut) {
    vkResetDescriptorPool(dev->device, dev->descPool, 0);
    VkCommandBuffer cmd;
    if (!vkgen_begin_single_cmd(dev, &cmd, errOut)) return 0;
    for (int32_t idx = start; idx < end; idx++) {
        if (!recordSingleDispatchOp(dev, cmd, &ops[idx], errOut)) {
            vkEndCommandBuffer(cmd);
            vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
            return 0;
        }
    }
    return vkgen_end_wait_cmd(dev, cmd, errOut);
}

int32_t vkgen_submit_batch(VkGenDevice *dev, const VkGenDispatchOp *ops, int32_t opCount,
                           int32_t maxOpsPerSlice, char **errOut) {
    if (!dev || (!ops && opCount > 0) || opCount < 0) {
        *errOut = vkgen_dup_err("vkgen_submit_batch: invalid args (dev=%p opCount=%d; expected non-NULL dev and opCount>=0)",
                                (const void *)dev, opCount);
        return -1;
    }
    if (opCount == 0) return 0;
    int32_t sliceCap = (maxOpsPerSlice <= 0) ? 32 : ((maxOpsPerSlice > 256) ? 256 : maxOpsPerSlice);
    for (int32_t cursor = 0; cursor < opCount; cursor += sliceCap) {
        int32_t sliceEnd = (cursor + sliceCap < opCount) ? (cursor + sliceCap) : opCount;
        if (!submitDispatchSlice(dev, ops, cursor, sliceEnd, errOut)) return -1;
    }
    return 0;
}
