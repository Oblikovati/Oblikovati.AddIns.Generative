/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_internal.h"
#include <stdlib.h>
#include <string.h>

/* Cap each staging ring slot at 8 MB (32 MB max across 4 slots); transfers
 * larger than 8 MB stream seamlessly in <= 8 MB ring-pipelined chunks so
 * staging memory stays bounded well inside the < 900 MB 12M-DOF budget (#6, #10). */
#define OBK_VK_MAX_RING_SLOT_BYTES (8ull * 1024ull * 1024ull)

static VkDeviceSize alignUp256(VkDeviceSize sz) {
    if (sz < 256) sz = 256;
    return (sz + 255u) & ~(VkDeviceSize)255u;
}

void vkgen_destroy_staging(VkGenDevice *dev) {
    if (!dev || dev->staging.buffer == VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(dev->device);
    for (int i = 0; i < OBK_VK_RING_SLOTS; i++) {
        if (dev->staging.fences[i]) vkDestroyFence(dev->device, dev->staging.fences[i], NULL);
        if (dev->staging.cmds[i]) vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &dev->staging.cmds[i]);
    }
    if (dev->staging.mapped) vkUnmapMemory(dev->device, dev->staging.memory);
    vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
    vkFreeMemory(dev->device, dev->staging.memory, NULL);
    memset(&dev->staging, 0, sizeof(dev->staging));
}

static int bindAndMapStagingMemory(VkGenDevice *dev, VkDeviceSize allocSize, uint32_t memType, char **errOut) {
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, allocSize, memType};
    VkResult r = vkAllocateMemory(dev->device, &mai, NULL, &dev->staging.memory);
    if (r == VK_SUCCESS) r = vkBindBufferMemory(dev->device, dev->staging.buffer, dev->staging.memory, 0);
    if (r == VK_SUCCESS) r = vkMapMemory(dev->device, dev->staging.memory, 0, VK_WHOLE_SIZE, 0, &dev->staging.mapped);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("staging ring memory init failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    dev->staging.allocBytes = allocSize;
    return 1;
}

static int allocateStagingBufferAndMemory(VkGenDevice *dev, VkDeviceSize total, char **errOut) {
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, total,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    VkResult r = vkCreateBuffer(dev->device, &bci, NULL, &dev->staging.buffer);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateBuffer(staging %llu B) failed (VkResult=%d; expected VK_SUCCESS=0)", (unsigned long long)total, (int)r);
        return 0;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, dev->staging.buffer, &req);
    uint32_t memType = 0;
    VkMemoryPropertyFlags hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!vkgen_find_memory_type(dev->physicalDevice, req.memoryTypeBits, hostFlags, &memType)) {
        *errOut = vkgen_dup_err("no HOST_VISIBLE|HOST_COHERENT memory (typeBits=0x%x; expected >= 1 matching heap)", req.memoryTypeBits);
        return 0;
    }
    return bindAndMapStagingMemory(dev, req.size, memType, errOut);
}

static int allocateStagingCmdsAndFences(VkGenDevice *dev, char **errOut) {
    VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL,
                                        dev->cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, OBK_VK_RING_SLOTS};
    VkResult r = vkAllocateCommandBuffers(dev->device, &cbai, dev->staging.cmds);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkAllocateCommandBuffers(staging) failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, VK_FENCE_CREATE_SIGNALED_BIT};
    for (int i = 0; i < OBK_VK_RING_SLOTS; i++) {
        r = vkCreateFence(dev->device, &fci, NULL, &dev->staging.fences[i]);
        if (r != VK_SUCCESS) {
            *errOut = vkgen_dup_err("vkCreateFence(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", i, (int)r);
            return 0;
        }
    }
    return 1;
}

int vkgen_ensure_staging(VkGenDevice *dev, VkDeviceSize slotBytes, char **errOut) {
    if (slotBytes > OBK_VK_MAX_RING_SLOT_BYTES) slotBytes = OBK_VK_MAX_RING_SLOT_BYTES;
    VkDeviceSize alignedSlot = alignUp256(slotBytes);
    if (dev->staging.buffer != VK_NULL_HANDLE && dev->staging.slotCapacity >= alignedSlot) return 1;
    vkgen_destroy_staging(dev);

    VkDeviceSize cap = 1024u * 1024u;
    while (cap < alignedSlot && cap < OBK_VK_MAX_RING_SLOT_BYTES) cap *= 2u;
    VkDeviceSize total = cap * (VkDeviceSize)OBK_VK_RING_SLOTS;
    if (!allocateStagingBufferAndMemory(dev, total, errOut) || !allocateStagingCmdsAndFences(dev, errOut)) {
        vkgen_destroy_staging(dev);
        return 0;
    }
    dev->staging.slotCapacity = cap;
    dev->staging.totalCapacity = total;
    dev->staging.head = 0;
    vkgen_update_peak_vram(dev);
    return 1;
}

static void restoreSignaledFence(VkGenDevice *dev, int32_t slot) {
    if (dev->staging.fences[slot] != VK_NULL_HANDLE) {
        vkDestroyFence(dev->device, dev->staging.fences[slot], NULL);
    }
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, VK_FENCE_CREATE_SIGNALED_BIT};
    vkCreateFence(dev->device, &fci, NULL, &dev->staging.fences[slot]);
}

static int acquireRingSlot(VkGenDevice *dev, VkDeviceSize chunkBytes, int32_t *slotOut, VkDeviceSize *offsetOut, char **errOut) {
    if (!vkgen_ensure_staging(dev, chunkBytes, errOut)) return 0;
    int32_t slot = dev->staging.head;
    dev->staging.head = (slot + 1) % OBK_VK_RING_SLOTS;
    VkResult r = vkWaitForFences(dev->device, 1, &dev->staging.fences[slot], VK_TRUE, UINT64_MAX);
    if (r == VK_SUCCESS) r = vkResetCommandBuffer(dev->staging.cmds[slot], 0);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("acquireRingSlot(%d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    *slotOut = slot;
    *offsetOut = (VkDeviceSize)slot * dev->staging.slotCapacity;
    return 1;
}

static int submitRingCmd(VkGenDevice *dev, int32_t slot, char **errOut) {
    VkResult r = vkResetFences(dev->device, 1, &dev->staging.fences[slot]);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkResetFences(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &dev->staging.cmds[slot], 0, NULL};
    r = vkQueueSubmit(dev->queue, 1, &si, dev->staging.fences[slot]);
    if (r != VK_SUCCESS) {
        restoreSignaledFence(dev, slot);
        *errOut = vkgen_dup_err("vkQueueSubmit(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    return 1;
}

static int validateTransferTarget(VkGenDevice *dev, int32_t bufferId, uint64_t byteSize, const char *fnName, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("%s: invalid bufferId=%d (expected active SSBO 0..%d)", fnName, bufferId, OBK_VK_MAX_BUFFERS - 1);
        return 0;
    }
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("%s: size %llu exceeds buffer %d capacity %llu (expected <= capacity)",
                                fnName, (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return 0;
    }
    return 1;
}

static int recordAndSubmitCopy(VkGenDevice *dev, int32_t slot, VkBuffer srcBuf, VkBuffer dstBuf,
                               VkBufferCopy region, int barrierBefore, char **errOut) {
    VkCommandBuffer cmd = dev->staging.cmds[slot];
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    VkResult r = vkBeginCommandBuffer(cmd, &begin);
    if (r == VK_SUCCESS) {
        if (barrierBefore) vkgen_record_barrier2(cmd);
        vkCmdCopyBuffer(cmd, srcBuf, dstBuf, 1, &region);
        if (!barrierBefore) vkgen_record_barrier2(cmd);
        r = vkEndCommandBuffer(cmd);
    }
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("record copy(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    return submitRingCmd(dev, slot, errOut);
}

static int transferOneChunk(VkGenDevice *dev, int32_t bufferId, void *hostPtr, VkDeviceSize cursor,
                            VkDeviceSize chunk, int isUpload, char **errOut) {
    int32_t slot = 0;
    VkDeviceSize ringOff = 0;
    if (!acquireRingSlot(dev, chunk, &slot, &ringOff, errOut)) return 0;
    if (isUpload) {
        memcpy((uint8_t *)dev->staging.mapped + ringOff, (const uint8_t *)hostPtr + cursor, (size_t)chunk);
        VkBufferCopy reg = {ringOff, cursor, chunk};
        return recordAndSubmitCopy(dev, slot, dev->staging.buffer, dev->buffers[bufferId].buffer, reg, 0, errOut);
    }
    VkBufferCopy reg = {cursor, ringOff, chunk};
    if (!recordAndSubmitCopy(dev, slot, dev->buffers[bufferId].buffer, dev->staging.buffer, reg, 1, errOut)) return 0;
    VkResult r = vkWaitForFences(dev->device, 1, &dev->staging.fences[slot], VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkWaitForFences(download slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    memcpy((uint8_t *)hostPtr + cursor, (const uint8_t *)dev->staging.mapped + ringOff, (size_t)chunk);
    return 1;
}

static int32_t runChunkedTransfer(VkGenDevice *dev, int32_t bufferId, void *hostPtr, uint64_t byteSize,
                                  int isUpload, const char *fnName, char **errOut) {
    if (!validateTransferTarget(dev, bufferId, byteSize, fnName, errOut)) return -1;
    for (VkDeviceSize cursor = 0; cursor < (VkDeviceSize)byteSize;) {
        VkDeviceSize chunk = (VkDeviceSize)byteSize - cursor;
        if (chunk > OBK_VK_MAX_RING_SLOT_BYTES) chunk = OBK_VK_MAX_RING_SLOT_BYTES;
        if (!transferOneChunk(dev, bufferId, hostPtr, cursor, chunk, isUpload, errOut)) return -1;
        cursor += chunk;
    }
    return 0;
}

int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut) {
    return runChunkedTransfer(dev, bufferId, (void *)src, byteSize, 1, "vkgen_upload", errOut);
}

int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut) {
    return runChunkedTransfer(dev, bufferId, dst, byteSize, 0, "vkgen_download", errOut);
}
