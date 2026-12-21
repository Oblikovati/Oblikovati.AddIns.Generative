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
    if (slotBytes > OBK_VK_MAX_RING_SLOT_BYTES) {
        slotBytes = OBK_VK_MAX_RING_SLOT_BYTES;
    }
    VkDeviceSize alignedSlot = alignUp256(slotBytes);
    if (dev->staging.buffer != VK_NULL_HANDLE && dev->staging.slotCapacity >= alignedSlot) {
        return 1;
    }
    vkgen_destroy_staging(dev);

    VkDeviceSize cap = 1024u * 1024u;
    while (cap < alignedSlot && cap < OBK_VK_MAX_RING_SLOT_BYTES) cap *= 2u;
    VkDeviceSize total = cap * (VkDeviceSize)OBK_VK_RING_SLOTS;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = total;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(dev->device, &bci, NULL, &dev->staging.buffer);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateBuffer(staging ring %llu B) failed (VkResult=%d; expected VK_SUCCESS=0)",
                                (unsigned long long)total, (int)r);
        return 0;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, dev->staging.buffer, &req);
    uint32_t memType = 0;
    if (!vkgen_find_memory_type(dev->physicalDevice, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &memType)) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        dev->staging.buffer = VK_NULL_HANDLE;
        *errOut = vkgen_dup_err("no HOST_VISIBLE|HOST_COHERENT memory (typeBits=0x%x; expected >= 1 matching heap)",
                                req.memoryTypeBits);
        return 0;
    }
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    r = vkAllocateMemory(dev->device, &mai, NULL, &dev->staging.memory);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        dev->staging.buffer = VK_NULL_HANDLE;
        *errOut = vkgen_dup_err("vkAllocateMemory(staging ring %llu B) failed (VkResult=%d; expected VK_SUCCESS=0)",
                                (unsigned long long)req.size, (int)r);
        return 0;
    }
    r = vkBindBufferMemory(dev->device, dev->staging.buffer, dev->staging.memory, 0);
    if (r != VK_SUCCESS) {
        vkgen_destroy_staging(dev);
        *errOut = vkgen_dup_err("vkBindBufferMemory(staging ring) failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    r = vkMapMemory(dev->device, dev->staging.memory, 0, VK_WHOLE_SIZE, 0, &dev->staging.mapped);
    if (r != VK_SUCCESS) {
        vkgen_destroy_staging(dev);
        *errOut = vkgen_dup_err("vkMapMemory(staging ring) failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = dev->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = OBK_VK_RING_SLOTS;
    r = vkAllocateCommandBuffers(dev->device, &cbai, dev->staging.cmds);
    if (r != VK_SUCCESS) {
        vkgen_destroy_staging(dev);
        *errOut = vkgen_dup_err("vkAllocateCommandBuffers(staging ring) failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < OBK_VK_RING_SLOTS; i++) {
        r = vkCreateFence(dev->device, &fci, NULL, &dev->staging.fences[i]);
        if (r != VK_SUCCESS) {
            vkgen_destroy_staging(dev);
            *errOut = vkgen_dup_err("vkCreateFence(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", i, (int)r);
            return 0;
        }
    }
    dev->staging.slotCapacity = cap;
    dev->staging.totalCapacity = total;
    dev->staging.head = 0;
    return 1;
}

static void restoreSignaledFence(VkGenDevice *dev, int32_t slot) {
    if (dev->staging.fences[slot] != VK_NULL_HANDLE) {
        vkDestroyFence(dev->device, dev->staging.fences[slot], NULL);
    }
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    vkCreateFence(dev->device, &fci, NULL, &dev->staging.fences[slot]);
}

static int acquireRingSlot(VkGenDevice *dev, VkDeviceSize chunkBytes, int32_t *slotOut, VkDeviceSize *offsetOut, char **errOut) {
    if (!vkgen_ensure_staging(dev, chunkBytes, errOut)) return 0;
    int32_t slot = dev->staging.head;
    dev->staging.head = (slot + 1) % OBK_VK_RING_SLOTS;
    VkResult r = vkWaitForFences(dev->device, 1, &dev->staging.fences[slot], VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkWaitForFences(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    r = vkResetCommandBuffer(dev->staging.cmds[slot], 0);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkResetCommandBuffer(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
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
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &dev->staging.cmds[slot];
    r = vkQueueSubmit(dev->queue, 1, &si, dev->staging.fences[slot]);
    if (r != VK_SUCCESS) {
        restoreSignaledFence(dev, slot);
        *errOut = vkgen_dup_err("vkQueueSubmit(slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", slot, (int)r);
        return 0;
    }
    return 1;
}

int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_upload: invalid bufferId=%d (expected active SSBO 0..%d)", bufferId, OBK_VK_MAX_BUFFERS - 1);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("vkgen_upload: size %llu exceeds buffer %d capacity %llu (expected <= capacity)",
                                (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    VkDeviceSize cursor = 0;
    while (cursor < (VkDeviceSize)byteSize) {
        VkDeviceSize chunk = (VkDeviceSize)byteSize - cursor;
        if (chunk > OBK_VK_MAX_RING_SLOT_BYTES) chunk = OBK_VK_MAX_RING_SLOT_BYTES;
        int32_t ringSlot = 0;
        VkDeviceSize ringOff = 0;
        if (!acquireRingSlot(dev, chunk, &ringSlot, &ringOff, errOut)) return -1;
        memcpy((uint8_t *)dev->staging.mapped + ringOff, (const uint8_t *)src + cursor, (size_t)chunk);

        VkCommandBuffer cmd = dev->staging.cmds[ringSlot];
        VkCommandBufferBeginInfo begin;
        memset(&begin, 0, sizeof(begin));
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult r = vkBeginCommandBuffer(cmd, &begin);
        if (r != VK_SUCCESS) {
            *errOut = vkgen_dup_err("vkBeginCommandBuffer(upload slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", ringSlot, (int)r);
            return -1;
        }
        VkBufferCopy region = {ringOff, cursor, chunk};
        vkCmdCopyBuffer(cmd, dev->staging.buffer, dev->buffers[bufferId].buffer, 1, &region);
        vkgen_record_barrier2(cmd);
        r = vkEndCommandBuffer(cmd);
        if (r != VK_SUCCESS) {
            *errOut = vkgen_dup_err("vkEndCommandBuffer(upload slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", ringSlot, (int)r);
            return -1;
        }
        if (!submitRingCmd(dev, ringSlot, errOut)) return -1;
        cursor += chunk;
    }
    return 0;
}

int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = vkgen_dup_err("vkgen_download: invalid bufferId=%d (expected active SSBO 0..%d)", bufferId, OBK_VK_MAX_BUFFERS - 1);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = vkgen_dup_err("vkgen_download: size %llu exceeds buffer %d capacity %llu (expected <= capacity)",
                                (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    VkDeviceSize cursor = 0;
    while (cursor < (VkDeviceSize)byteSize) {
        VkDeviceSize chunk = (VkDeviceSize)byteSize - cursor;
        if (chunk > OBK_VK_MAX_RING_SLOT_BYTES) chunk = OBK_VK_MAX_RING_SLOT_BYTES;
        int32_t ringSlot = 0;
        VkDeviceSize ringOff = 0;
        if (!acquireRingSlot(dev, chunk, &ringSlot, &ringOff, errOut)) return -1;

        VkCommandBuffer cmd = dev->staging.cmds[ringSlot];
        VkCommandBufferBeginInfo begin;
        memset(&begin, 0, sizeof(begin));
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult r = vkBeginCommandBuffer(cmd, &begin);
        if (r != VK_SUCCESS) {
            *errOut = vkgen_dup_err("vkBeginCommandBuffer(download slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", ringSlot, (int)r);
            return -1;
        }
        vkgen_record_barrier2(cmd);
        VkBufferCopy region = {cursor, ringOff, chunk};
        vkCmdCopyBuffer(cmd, dev->buffers[bufferId].buffer, dev->staging.buffer, 1, &region);
        r = vkEndCommandBuffer(cmd);
        if (r != VK_SUCCESS) {
            *errOut = vkgen_dup_err("vkEndCommandBuffer(download slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", ringSlot, (int)r);
            return -1;
        }
        if (!submitRingCmd(dev, ringSlot, errOut)) return -1;
        r = vkWaitForFences(dev->device, 1, &dev->staging.fences[ringSlot], VK_TRUE, UINT64_MAX);
        if (r != VK_SUCCESS) {
            *errOut = vkgen_dup_err("vkWaitForFences(download slot %d) failed (VkResult=%d; expected VK_SUCCESS=0)", ringSlot, (int)r);
            return -1;
        }
        memcpy((uint8_t *)dst + cursor, (const uint8_t *)dev->staging.mapped + ringOff, (size_t)chunk);
        cursor += chunk;
    }
    return 0;
}
