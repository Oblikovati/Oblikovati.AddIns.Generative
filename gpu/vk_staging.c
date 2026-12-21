/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_internal.h"
#include <stdlib.h>
#include <string.h>

static VkDeviceSize alignUp256(VkDeviceSize sz) {
    if (sz < 256) sz = 256;
    return (sz + 255u) & ~(VkDeviceSize)255u;
}

void vkgen_destroy_staging(VkGenDevice *dev) {
    if (!dev || dev->staging.buffer == VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(dev->device);
    for (int i = 0; i < OBK_VK_RING_SLOTS; i++) {
        if (dev->staging.fences[i] != VK_NULL_HANDLE) {
            vkDestroyFence(dev->device, dev->staging.fences[i], NULL);
        }
        if (dev->staging.cmds[i] != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &dev->staging.cmds[i]);
        }
    }
    if (dev->staging.mapped) vkUnmapMemory(dev->device, dev->staging.memory);
    vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
    vkFreeMemory(dev->device, dev->staging.memory, NULL);
    memset(&dev->staging, 0, sizeof(dev->staging));
}

int vkgen_ensure_staging(VkGenDevice *dev, VkDeviceSize slotBytes, char **errOut) {
    VkDeviceSize alignedSlot = alignUp256(slotBytes);
    if (dev->staging.buffer != VK_NULL_HANDLE && dev->staging.slotCapacity >= alignedSlot) {
        return 1;
    }
    vkgen_destroy_staging(dev);

    VkDeviceSize cap = 1024u * 1024u;
    while (cap < alignedSlot) cap *= 2u;
    VkDeviceSize total = cap * (VkDeviceSize)OBK_VK_RING_SLOTS;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = total;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev->device, &bci, NULL, &dev->staging.buffer) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateBuffer(staging ring %llu bytes) failed", (unsigned long long)total);
        return 0;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, dev->staging.buffer, &req);
    uint32_t memType = 0;
    if (!vkgen_find_memory_type(dev->physicalDevice, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &memType)) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        dev->staging.buffer = VK_NULL_HANDLE;
        *errOut = vkgen_dup_err("no host-visible coherent memory for %llu-byte staging ring", (unsigned long long)total);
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
        *errOut = vkgen_dup_err("vkAllocateMemory(staging ring %llu bytes) failed", (unsigned long long)req.size);
        return 0;
    }
    vkBindBufferMemory(dev->device, dev->staging.buffer, dev->staging.memory, 0);
    if (vkMapMemory(dev->device, dev->staging.memory, 0, VK_WHOLE_SIZE, 0, &dev->staging.mapped) != VK_SUCCESS) {
        vkgen_destroy_staging(dev);
        *errOut = vkgen_dup_err("vkMapMemory(staging ring) failed");
        return 0;
    }
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = dev->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = OBK_VK_RING_SLOTS;
    if (vkAllocateCommandBuffers(dev->device, &cbai, dev->staging.cmds) != VK_SUCCESS) {
        vkgen_destroy_staging(dev);
        *errOut = vkgen_dup_err("vkAllocateCommandBuffers(staging ring) failed");
        return 0;
    }
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < OBK_VK_RING_SLOTS; i++) {
        if (vkCreateFence(dev->device, &fci, NULL, &dev->staging.fences[i]) != VK_SUCCESS) {
            vkgen_destroy_staging(dev);
            *errOut = vkgen_dup_err("vkCreateFence(staging ring slot %d) failed", i);
            return 0;
        }
    }
    dev->staging.slotCapacity = cap;
    dev->staging.totalCapacity = total;
    dev->staging.head = 0;
    return 1;
}

static int acquireRingSlot(VkGenDevice *dev, VkDeviceSize byteSize, int32_t *slotOut, VkDeviceSize *offsetOut, char **errOut) {
    if (!vkgen_ensure_staging(dev, byteSize, errOut)) return 0;
    int32_t slot = dev->staging.head;
    dev->staging.head = (slot + 1) % OBK_VK_RING_SLOTS;
    if (vkWaitForFences(dev->device, 1, &dev->staging.fences[slot], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkWaitForFences(ring slot %d) failed", slot);
        return 0;
    }
    vkResetFences(dev->device, 1, &dev->staging.fences[slot]);
    vkResetCommandBuffer(dev->staging.cmds[slot], 0);
    *slotOut = slot;
    *offsetOut = (VkDeviceSize)slot * dev->staging.slotCapacity;
    return 1;
}

int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_upload: invalid bufferId=%d (expected active SSBO)", bufferId);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("vkgen_upload: size %llu exceeds buffer %d capacity %llu",
                                (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    int32_t ringSlot = 0;
    VkDeviceSize ringOff = 0;
    if (!acquireRingSlot(dev, (VkDeviceSize)byteSize, &ringSlot, &ringOff, errOut)) return -1;
    memcpy((uint8_t *)dev->staging.mapped + ringOff, src, (size_t)byteSize);

    VkCommandBuffer cmd = dev->staging.cmds[ringSlot];
    VkCommandBufferBeginInfo begin;
    memset(&begin, 0, sizeof(begin));
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);

    VkBufferCopy region;
    region.srcOffset = ringOff;
    region.dstOffset = 0;
    region.size = (VkDeviceSize)byteSize;
    vkCmdCopyBuffer(cmd, dev->staging.buffer, dev->buffers[bufferId].buffer, 1, &region);
    vkgen_record_barrier2(cmd);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(dev->queue, 1, &si, dev->staging.fences[ringSlot]) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkQueueSubmit(upload ring slot %d) failed", ringSlot);
        return -1;
    }
    return 0;
}

int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_download: invalid bufferId=%d (expected active SSBO)", bufferId);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("vkgen_download: size %llu exceeds buffer %d capacity %llu",
                                (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    int32_t ringSlot = 0;
    VkDeviceSize ringOff = 0;
    if (!acquireRingSlot(dev, (VkDeviceSize)byteSize, &ringSlot, &ringOff, errOut)) return -1;

    VkCommandBuffer cmd = dev->staging.cmds[ringSlot];
    VkCommandBufferBeginInfo begin;
    memset(&begin, 0, sizeof(begin));
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    vkgen_record_barrier2(cmd);

    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = ringOff;
    region.size = (VkDeviceSize)byteSize;
    vkCmdCopyBuffer(cmd, dev->buffers[bufferId].buffer, dev->staging.buffer, 1, &region);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(dev->queue, 1, &si, dev->staging.fences[ringSlot]) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkQueueSubmit(download ring slot %d) failed", ringSlot);
        return -1;
    }
    if (vkWaitForFences(dev->device, 1, &dev->staging.fences[ringSlot], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkWaitForFences(download ring slot %d) failed", ringSlot);
        return -1;
    }
    memcpy(dst, (const uint8_t *)dev->staging.mapped + ringOff, (size_t)byteSize);
    return 0;
}
