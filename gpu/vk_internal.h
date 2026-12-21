/* SPDX-License-Identifier: Apache-2.0 */

#ifndef OBK_GEN_VK_INTERNAL_H
#define OBK_GEN_VK_INTERNAL_H

#include "vk_backend.h"
#include <vulkan/vulkan.h>

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize capacity;
    VkDeviceSize allocBytes;
    int32_t inUse;
    int32_t allocated;
} SsboSlot;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDeviceSize slotCapacity;
    VkDeviceSize totalCapacity;
    VkDeviceSize allocBytes;
    VkFence fences[OBK_VK_RING_SLOTS];
    VkCommandBuffer cmds[OBK_VK_RING_SLOTS];
    int32_t head;
} StagingRing;

typedef struct {
    uint32_t bindingCount;
    VkDescriptorSetLayout layout;
} LayoutCacheEntry;

typedef struct {
    VkPipeline pipeline;
    VkPipelineLayout pipeLayout;
    VkDescriptorSetLayout setLayout;
    uint32_t bindingCount;
    uint32_t pushBytes;
    int32_t active;
} PipelineSlot;

struct VkGenDevice {
    VkInstance instance;
    VkDebugUtilsMessengerEXT debugMessenger;
    PFN_vkDestroyDebugUtilsMessengerEXT pfnDestroyMessenger;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue queue;
    uint32_t queueFamily;
    VkCommandPool cmdPool;
    VkDescriptorPool descPool;

    LayoutCacheEntry layoutCache[OBK_VK_MAX_BINDINGS + 1];
    PipelineSlot pipelines[OBK_VK_MAX_PIPELINES];
    SsboSlot buffers[OBK_VK_MAX_BUFFERS];
    StagingRing staging;

    VkDeviceSize liveSsboBytes;
    VkDeviceSize peakTotalBytes;
    int32_t validationErrors;
    char lastValidationMsg[512];
};

char *vkgen_dup_err(const char *fmt, ...);
void vkgen_update_peak_vram(VkGenDevice *dev);
int vkgen_find_memory_type(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags req, uint32_t *out);
void vkgen_record_barrier2(VkCommandBuffer cmd);
int vkgen_ensure_staging(VkGenDevice *dev, VkDeviceSize slotBytes, char **errOut);
void vkgen_destroy_staging(VkGenDevice *dev);
int vkgen_begin_single_cmd(VkGenDevice *dev, VkCommandBuffer *cmdOut, char **errOut);
int vkgen_end_wait_cmd(VkGenDevice *dev, VkCommandBuffer cmd, char **errOut);

#endif
