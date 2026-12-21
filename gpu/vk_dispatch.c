/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_internal.h"
#include <stdlib.h>
#include <string.h>

static VkDeviceSize alignUp4(VkDeviceSize sz) {
    if (sz < 16) sz = 16;
    return (sz + 3u) & ~(VkDeviceSize)3u;
}

int vkgen_ensure_staging(VkGenDevice *dev, VkDeviceSize needed, char **errOut) {
    if (needed == 0) needed = 64;
    if (dev->staging.buffer != VK_NULL_HANDLE && dev->staging.capacity >= needed) {
        return 1;
    }
    if (dev->staging.buffer != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev->device);
        vkUnmapMemory(dev->device, dev->staging.memory);
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        vkFreeMemory(dev->device, dev->staging.memory, NULL);
        memset(&dev->staging, 0, sizeof(dev->staging));
    }
    VkDeviceSize cap = 4u * 1024u * 1024u;
    while (cap < needed) cap *= 2u;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = cap;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev->device, &bci, NULL, &dev->staging.buffer) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateBuffer(staging %llu bytes) failed", (unsigned long long)cap);
        return 0;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, dev->staging.buffer, &req);
    uint32_t memType = 0;
    if (!vkgen_find_memory_type(dev->physicalDevice, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &memType)) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        dev->staging.buffer = VK_NULL_HANDLE;
        *errOut = vkgen_dup_err("no host-visible coherent memory for %llu-byte staging ring", (unsigned long long)cap);
        return 0;
    }
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    if (vkAllocateMemory(dev->device, &mai, NULL, &dev->staging.memory) != VK_SUCCESS) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        dev->staging.buffer = VK_NULL_HANDLE;
        *errOut = vkgen_dup_err("vkAllocateMemory(staging %llu bytes) failed", (unsigned long long)req.size);
        return 0;
    }
    vkBindBufferMemory(dev->device, dev->staging.buffer, dev->staging.memory, 0);
    if (vkMapMemory(dev->device, dev->staging.memory, 0, VK_WHOLE_SIZE, 0, &dev->staging.mapped) != VK_SUCCESS) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        vkFreeMemory(dev->device, dev->staging.memory, NULL);
        memset(&dev->staging, 0, sizeof(dev->staging));
        *errOut = vkgen_dup_err("vkMapMemory(staging) failed");
        return 0;
    }
    dev->staging.capacity = cap;
    return 1;
}

int32_t vkgen_alloc_buffer(VkGenDevice *dev, uint64_t byteSize, char **errOut) {
    if (!dev) {
        *errOut = vkgen_dup_err("vkgen_alloc_buffer: NULL device");
        return -1;
    }
    VkDeviceSize aligned = alignUp4((VkDeviceSize)byteSize);
    int bestSlot = -1;
    VkDeviceSize bestCap = ~(VkDeviceSize)0;
    int freeSlot = -1;
    for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
        if (dev->buffers[i].allocated && !dev->buffers[i].inUse && dev->buffers[i].capacity >= aligned) {
            if (dev->buffers[i].capacity < bestCap) {
                bestCap = dev->buffers[i].capacity;
                bestSlot = i;
            }
        }
        if (!dev->buffers[i].allocated && freeSlot < 0) {
            freeSlot = i;
        }
    }
    if (bestSlot >= 0) {
        dev->buffers[bestSlot].inUse = 1;
        return bestSlot;
    }
    if (freeSlot < 0) {
        for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
            if (dev->buffers[i].allocated && !dev->buffers[i].inUse) {
                vkDestroyBuffer(dev->device, dev->buffers[i].buffer, NULL);
                vkFreeMemory(dev->device, dev->buffers[i].memory, NULL);
                memset(&dev->buffers[i], 0, sizeof(SsboSlot));
                freeSlot = i;
                break;
            }
        }
    }
    if (freeSlot < 0) {
        *errOut = vkgen_dup_err("SSBO pool exhausted (max=%d buffers)", OBK_VK_MAX_BUFFERS);
        return -1;
    }

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = aligned;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    SsboSlot *slot = &dev->buffers[freeSlot];
    if (vkCreateBuffer(dev->device, &bci, NULL, &slot->buffer) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateBuffer(SSBO %llu bytes) failed", (unsigned long long)aligned);
        return -1;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, slot->buffer, &req);
    uint32_t memType = 0;
    if (!vkgen_find_memory_type(dev->physicalDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memType)) {
        vkDestroyBuffer(dev->device, slot->buffer, NULL);
        memset(slot, 0, sizeof(*slot));
        *errOut = vkgen_dup_err("no DEVICE_LOCAL memory type for %llu-byte SSBO", (unsigned long long)aligned);
        return -1;
    }
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    if (vkAllocateMemory(dev->device, &mai, NULL, &slot->memory) != VK_SUCCESS) {
        vkDestroyBuffer(dev->device, slot->buffer, NULL);
        memset(slot, 0, sizeof(*slot));
        *errOut = vkgen_dup_err("vkAllocateMemory(SSBO %llu bytes) failed", (unsigned long long)req.size);
        return -1;
    }
    vkBindBufferMemory(dev->device, slot->buffer, slot->memory, 0);
    slot->capacity = aligned;
    slot->allocated = 1;
    slot->inUse = 1;
    return freeSlot;
}

int32_t vkgen_free_buffer(VkGenDevice *dev, int32_t bufferId, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].allocated) {
        *errOut = vkgen_dup_err("vkgen_free_buffer: invalid bufferId=%d", bufferId);
        return -1;
    }
    dev->buffers[bufferId].inUse = 0;
    return 0;
}

int32_t vkgen_zero_buffer(VkGenDevice *dev, int32_t bufferId, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_zero_buffer: invalid bufferId=%d", bufferId);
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

int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_upload: invalid bufferId=%d", bufferId);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("vkgen_upload: size %llu exceeds buffer %d capacity %llu",
                                (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    if (!vkgen_ensure_staging(dev, (VkDeviceSize)byteSize, errOut)) return -1;
    memcpy(dev->staging.mapped, src, (size_t)byteSize);

    VkCommandBuffer cmd;
    if (!vkgen_begin_single_cmd(dev, &cmd, errOut)) return -1;
    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = (VkDeviceSize)byteSize;
    vkCmdCopyBuffer(cmd, dev->staging.buffer, dev->buffers[bufferId].buffer, 1, &region);
    vkgen_record_barrier2(cmd);
    return vkgen_end_wait_cmd(dev, cmd, errOut) ? 0 : -1;
}

int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_download: invalid bufferId=%d", bufferId);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("vkgen_download: size %llu exceeds buffer %d capacity %llu",
                                (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    if (!vkgen_ensure_staging(dev, (VkDeviceSize)byteSize, errOut)) return -1;

    VkCommandBuffer cmd;
    if (!vkgen_begin_single_cmd(dev, &cmd, errOut)) return -1;
    vkgen_record_barrier2(cmd);
    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = (VkDeviceSize)byteSize;
    vkCmdCopyBuffer(cmd, dev->buffers[bufferId].buffer, dev->staging.buffer, 1, &region);
    if (!vkgen_end_wait_cmd(dev, cmd, errOut)) return -1;

    memcpy(dst, dev->staging.mapped, (size_t)byteSize);
    return 0;
}

static VkDescriptorSetLayout getOrCreateSetLayout(VkGenDevice *dev, uint32_t bindingCount, char **errOut) {
    if (bindingCount > OBK_VK_MAX_BINDINGS) {
        *errOut = vkgen_dup_err("bindingCount %u > OBK_VK_MAX_BINDINGS (%d)", bindingCount, OBK_VK_MAX_BINDINGS);
        return VK_NULL_HANDLE;
    }
    if (dev->layoutCache[bindingCount].layout != VK_NULL_HANDLE) {
        return dev->layoutCache[bindingCount].layout;
    }
    VkDescriptorSetLayoutBinding bindings[OBK_VK_MAX_BINDINGS];
    for (uint32_t i = 0; i < bindingCount; i++) {
        memset(&bindings[i], 0, sizeof(VkDescriptorSetLayoutBinding));
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = bindingCount;
    ci.pBindings = bindings;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(dev->device, &ci, NULL, &layout) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateDescriptorSetLayout(bindings=%u) failed", bindingCount);
        return VK_NULL_HANDLE;
    }
    dev->layoutCache[bindingCount].bindingCount = bindingCount;
    dev->layoutCache[bindingCount].layout = layout;
    return layout;
}

int32_t vkgen_create_pipeline(VkGenDevice *dev, uint32_t bindingCount, uint32_t pushConstantBytes,
                              const uint32_t *spv, size_t spvWords, char **errOut) {
    if (!dev || !spv || spvWords == 0) {
        *errOut = vkgen_dup_err("vkgen_create_pipeline: invalid arguments");
        return -1;
    }
    int slotIdx = -1;
    for (int i = 0; i < OBK_VK_MAX_PIPELINES; i++) {
        if (!dev->pipelines[i].active) {
            slotIdx = i;
            break;
        }
    }
    if (slotIdx < 0) {
        *errOut = vkgen_dup_err("pipeline slots exhausted (max=%d)", OBK_VK_MAX_PIPELINES);
        return -1;
    }
    VkDescriptorSetLayout setLayout = getOrCreateSetLayout(dev, bindingCount, errOut);
    if (setLayout == VK_NULL_HANDLE) return -1;

    VkPushConstantRange pcr;
    memset(&pcr, 0, sizeof(pcr));
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = pushConstantBytes;

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout;
    if (pushConstantBytes > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(dev->device, &plci, NULL, &pipeLayout) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreatePipelineLayout failed");
        return -1;
    }

    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spvWords * sizeof(uint32_t);
    smci.pCode = spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev->device, &smci, NULL, &mod) != VK_SUCCESS) {
        vkDestroyPipelineLayout(dev->device, pipeLayout, NULL);
        *errOut = vkgen_dup_err("vkCreateShaderModule failed");
        return -1;
    }

    VkComputePipelineCreateInfo pci;
    memset(&pci, 0, sizeof(pci));
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = mod;
    pci.stage.pName = "main";
    pci.layout = pipeLayout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(dev->device, VK_NULL_HANDLE, 1, &pci, NULL, &pipe);
    vkDestroyShaderModule(dev->device, mod, NULL);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(dev->device, pipeLayout, NULL);
        *errOut = vkgen_dup_err("vkCreateComputePipelines failed (VkResult=%d)", (int)r);
        return -1;
    }

    dev->pipelines[slotIdx].pipeline = pipe;
    dev->pipelines[slotIdx].pipeLayout = pipeLayout;
    dev->pipelines[slotIdx].setLayout = setLayout;
    dev->pipelines[slotIdx].bindingCount = bindingCount;
    dev->pipelines[slotIdx].pushBytes = pushConstantBytes;
    dev->pipelines[slotIdx].active = 1;
    return slotIdx;
}

int32_t vkgen_submit_batch(VkGenDevice *dev, const VkGenDispatchOp *ops, int32_t opCount,
                           int32_t maxOpsPerSlice, char **errOut) {
    if (!dev || (!ops && opCount > 0) || opCount < 0) {
        *errOut = vkgen_dup_err("vkgen_submit_batch: invalid arguments");
        return -1;
    }
    if (opCount == 0) return 0;
    if (maxOpsPerSlice <= 0) maxOpsPerSlice = 32;
    if (maxOpsPerSlice > 256) maxOpsPerSlice = 256;

    int32_t cursor = 0;
    while (cursor < opCount) {
        int32_t sliceEnd = cursor + maxOpsPerSlice;
        if (sliceEnd > opCount) sliceEnd = opCount;

        vkResetDescriptorPool(dev->device, dev->descPool, 0);
        VkCommandBuffer cmd;
        if (!vkgen_begin_single_cmd(dev, &cmd, errOut)) return -1;

        for (int32_t idx = cursor; idx < sliceEnd; idx++) {
            const VkGenDispatchOp *op = &ops[idx];
            if (op->pipelineId < 0 || op->pipelineId >= OBK_VK_MAX_PIPELINES || !dev->pipelines[op->pipelineId].active) {
                vkEndCommandBuffer(cmd);
                vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                *errOut = vkgen_dup_err("vkgen_submit_batch: invalid pipelineId=%d", op->pipelineId);
                return -1;
            }
            PipelineSlot *ps = &dev->pipelines[op->pipelineId];
            if ((uint32_t)op->bindingCount != ps->bindingCount) {
                vkEndCommandBuffer(cmd);
                vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                *errOut = vkgen_dup_err("pipeline %d expects %u bindings, got %d", op->pipelineId, ps->bindingCount, op->bindingCount);
                return -1;
            }
            VkDescriptorSetAllocateInfo dsai;
            memset(&dsai, 0, sizeof(dsai));
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = dev->descPool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &ps->setLayout;
            VkDescriptorSet dset = VK_NULL_HANDLE;
            if (vkAllocateDescriptorSets(dev->device, &dsai, &dset) != VK_SUCCESS) {
                vkEndCommandBuffer(cmd);
                vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                *errOut = vkgen_dup_err("vkAllocateDescriptorSets failed at op %d", idx);
                return -1;
            }

            VkDescriptorBufferInfo bInfos[OBK_VK_MAX_BINDINGS];
            VkWriteDescriptorSet writes[OBK_VK_MAX_BINDINGS];
            for (int32_t b = 0; b < op->bindingCount; b++) {
                int32_t bid = op->bufferIds[b];
                if (bid < 0 || bid >= OBK_VK_MAX_BUFFERS || !dev->buffers[bid].inUse) {
                    vkEndCommandBuffer(cmd);
                    vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                    *errOut = vkgen_dup_err("invalid bufferId=%d at binding %d", bid, b);
                    return -1;
                }
                memset(&bInfos[b], 0, sizeof(VkDescriptorBufferInfo));
                bInfos[b].buffer = dev->buffers[bid].buffer;
                bInfos[b].offset = 0;
                bInfos[b].range = VK_WHOLE_SIZE;

                memset(&writes[b], 0, sizeof(VkWriteDescriptorSet));
                writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[b].dstSet = dset;
                writes[b].dstBinding = (uint32_t)b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &bInfos[b];
            }
            if (op->bindingCount > 0) {
                vkUpdateDescriptorSets(dev->device, (uint32_t)op->bindingCount, writes, 0, NULL);
            }

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ps->pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ps->pipeLayout, 0, 1, &dset, 0, NULL);
            if (ps->pushBytes > 0) {
                uint32_t bytes = (op->pushBytes < ps->pushBytes) ? ps->pushBytes : ps->pushBytes;
                vkCmdPushConstants(cmd, ps->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, op->pushData);
            }
            uint32_t gx = op->groupX > 0 ? op->groupX : 1;
            uint32_t gy = op->groupY > 0 ? op->groupY : 1;
            uint32_t gz = op->groupZ > 0 ? op->groupZ : 1;
            vkCmdDispatch(cmd, gx, gy, gz);
            vkgen_record_barrier2(cmd);
        }

        if (!vkgen_end_wait_cmd(dev, cmd, errOut)) return -1;
        cursor = sliceEnd;
    }
    return 0;
}
