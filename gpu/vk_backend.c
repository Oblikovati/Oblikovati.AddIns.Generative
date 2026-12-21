/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_backend.h"
#include <vulkan/vulkan.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize capacity;
    int32_t inUse;
    int32_t allocated;
} SsboSlot;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDeviceSize capacity;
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

    int32_t validationErrors;
    char lastValidationMsg[512];
};

static char *dupErr(const char *fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    char *out = (char *)malloc(strlen(buf) + 1);
    if (out) {
        strcpy(out, buf);
    }
    return out;
}

void vkgen_free_error(char *err) { free(err); }

int32_t vkgen_validation_errors(const VkGenDevice *dev) {
    return dev ? dev->validationErrors : 0;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT *callbackData,
    void *userData) {
    (void)messageType;
    VkGenDevice *dev = (VkGenDevice *)userData;
    if (dev && (severity & (VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT))) {
        dev->validationErrors++;
        if (callbackData && callbackData->pMessage) {
            snprintf(dev->lastValidationMsg, sizeof(dev->lastValidationMsg), "%s", callbackData->pMessage);
        }
    }
    return VK_FALSE;
}

static int hasLayer(const char *name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceLayerProperties(&count, NULL) != VK_SUCCESS || count == 0) {
        return 0;
    }
    VkLayerProperties *props = (VkLayerProperties *)calloc(count, sizeof(VkLayerProperties));
    if (!props) return 0;
    vkEnumerateInstanceLayerProperties(&count, props);
    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(props[i].layerName, name) == 0) {
            found = 1;
            break;
        }
    }
    free(props);
    return found;
}

static int hasInstanceExt(const char *name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(NULL, &count, NULL) != VK_SUCCESS || count == 0) {
        return 0;
    }
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(count, sizeof(VkExtensionProperties));
    if (!exts) return 0;
    vkEnumerateInstanceExtensionProperties(NULL, &count, exts);
    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            found = 1;
            break;
        }
    }
    free(exts);
    return found;
}

static int deviceTypeRank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
        default: return 0;
    }
}

static int findComputeQueueFamily(VkPhysicalDevice phys) {
    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, NULL);
    if (qCount == 0) return -1;
    VkQueueFamilyProperties *qprops = (VkQueueFamilyProperties *)calloc(qCount, sizeof(VkQueueFamilyProperties));
    if (!qprops) return -1;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qprops);
    int family = -1;
    for (uint32_t i = 0; i < qCount; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            family = (int)i;
            break;
        }
    }
    free(qprops);
    return family;
}

static void querySubgroupSupport(VkPhysicalDevice phys, uint32_t *sizeOut, int32_t *arithOut) {
    VkPhysicalDeviceSubgroupProperties subProps;
    memset(&subProps, 0, sizeof(subProps));
    subProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceProperties2 props2;
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subProps;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    *sizeOut = subProps.subgroupSize;
    int hasStage = (subProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    int hasArith = (subProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    *arithOut = (hasStage && hasArith) ? 1 : 0;
}

static int findMemoryType(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags req, uint32_t *out) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) {
            *out = i;
            return 1;
        }
    }
    return 0;
}

static void recordComputeBarrier2(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;

    VkDependencyInfo dep;
    memset(&dep, 0, sizeof(dep));
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

static int ensureStagingCapacity(VkGenDevice *dev, VkDeviceSize needed, char **errOut) {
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
        *errOut = dupErr("vkCreateBuffer(staging %llu bytes) failed", (unsigned long long)cap);
        return 0;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, dev->staging.buffer, &req);
    uint32_t memType = 0;
    if (!findMemoryType(dev->physicalDevice, req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &memType)) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        dev->staging.buffer = VK_NULL_HANDLE;
        *errOut = dupErr("no host-visible coherent memory for %llu-byte staging ring", (unsigned long long)cap);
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
        *errOut = dupErr("vkAllocateMemory(staging %llu bytes) failed", (unsigned long long)req.size);
        return 0;
    }
    vkBindBufferMemory(dev->device, dev->staging.buffer, dev->staging.memory, 0);
    if (vkMapMemory(dev->device, dev->staging.memory, 0, VK_WHOLE_SIZE, 0, &dev->staging.mapped) != VK_SUCCESS) {
        vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
        vkFreeMemory(dev->device, dev->staging.memory, NULL);
        memset(&dev->staging, 0, sizeof(dev->staging));
        *errOut = dupErr("vkMapMemory(staging) failed");
        return 0;
    }
    dev->staging.capacity = cap;
    return 1;
}

static int runSingleTimeCmd(VkGenDevice *dev, VkCommandBuffer *cmdOut, char **errOut) {
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = dev->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(dev->device, &cbai, cmdOut) != VK_SUCCESS) {
        *errOut = dupErr("vkAllocateCommandBuffers failed");
        return 0;
    }
    VkCommandBufferBeginInfo begin;
    memset(&begin, 0, sizeof(begin));
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(*cmdOut, &begin) != VK_SUCCESS) {
        vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, cmdOut);
        *errOut = dupErr("vkBeginCommandBuffer failed");
        return 0;
    }
    return 1;
}

static int endAndWaitSingleCmd(VkGenDevice *dev, VkCommandBuffer cmd, char **errOut) {
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
        *errOut = dupErr("vkEndCommandBuffer failed");
        return 0;
    }
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult r = vkQueueSubmit(dev->queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) {
        r = vkQueueWaitIdle(dev->queue);
    }
    vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
    if (r != VK_SUCCESS) {
        *errOut = dupErr("vkQueueSubmit/WaitIdle failed (VkResult=%d)", (int)r);
        return 0;
    }
    return 1;
}

VkGenDevice *vkgen_create(int32_t enableValidation, VkGenDeviceInfo *infoOut, char **errOut) {
    VkGenDevice *dev = (VkGenDevice *)calloc(1, sizeof(VkGenDevice));
    if (!dev) {
        *errOut = dupErr("calloc VkGenDevice failed");
        return NULL;
    }
    const char *valLayer = "VK_LAYER_KHRONOS_validation";
    const char *dbgExt = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    int useVal = (enableValidation != 0) && hasLayer(valLayer) && hasInstanceExt(dbgExt);

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "oblikovati-generative";
    app.apiVersion = VK_API_VERSION_1_3;

    VkDebugUtilsMessengerCreateInfoEXT dbgCI;
    memset(&dbgCI, 0, sizeof(dbgCI));
    dbgCI.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    dbgCI.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dbgCI.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    dbgCI.pfnUserCallback = debugCallback;
    dbgCI.pUserData = dev;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (useVal) {
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = &valLayer;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = &dbgExt;
        ici.pNext = &dbgCI;
    }
    if (vkCreateInstance(&ici, NULL, &dev->instance) != VK_SUCCESS) {
        *errOut = dupErr("vkCreateInstance(Vulkan 1.3) failed");
        free(dev);
        return NULL;
    }
    if (useVal) {
        PFN_vkCreateDebugUtilsMessengerEXT pfnCreate =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(dev->instance, "vkCreateDebugUtilsMessengerEXT");
        dev->pfnDestroyMessenger =
            (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(dev->instance, "vkDestroyDebugUtilsMessengerEXT");
        if (pfnCreate) {
            pfnCreate(dev->instance, &dbgCI, NULL, &dev->debugMessenger);
        }
    }

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(dev->instance, &devCount, NULL);
    if (devCount == 0) {
        *errOut = dupErr("no Vulkan physical devices found");
        vkgen_destroy(dev);
        return NULL;
    }
    VkPhysicalDevice *devs = (VkPhysicalDevice *)calloc(devCount, sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(dev->instance, &devCount, devs);

    int bestRank = -1;
    int bestFamily = -1;
    VkPhysicalDeviceProperties bestProps;
    memset(&bestProps, 0, sizeof(bestProps));
    uint32_t bestSubSize = 0;
    int32_t bestSubArith = 0;

    for (uint32_t i = 0; i < devCount; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;
        int qf = findComputeQueueFamily(devs[i]);
        if (qf < 0) continue;
        uint32_t subSize = 0;
        int32_t subArith = 0;
        querySubgroupSupport(devs[i], &subSize, &subArith);
        if (!subArith) continue;
        int rank = deviceTypeRank(props.deviceType);
        if (rank > bestRank) {
            bestRank = rank;
            bestFamily = qf;
            dev->physicalDevice = devs[i];
            bestProps = props;
            bestSubSize = subSize;
            bestSubArith = subArith;
        }
    }
    free(devs);

    if (bestFamily < 0) {
        *errOut = dupErr("no Vulkan 1.3 compute device with subgroup arithmetic found");
        vkgen_destroy(dev);
        return NULL;
    }
    dev->queueFamily = (uint32_t)bestFamily;

    VkPhysicalDeviceVulkan13Features feat13;
    memset(&feat13, 0, sizeof(feat13));
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.synchronization2 = VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = dev->queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(dev->physicalDevice, &dci, NULL, &dev->device) != VK_SUCCESS) {
        *errOut = dupErr("vkCreateDevice(synchronization2) failed");
        vkgen_destroy(dev);
        return NULL;
    }
    vkGetDeviceQueue(dev->device, dev->queueFamily, 0, &dev->queue);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = dev->queueFamily;
    if (vkCreateCommandPool(dev->device, &cpci, NULL, &dev->cmdPool) != VK_SUCCESS) {
        *errOut = dupErr("vkCreateCommandPool failed");
        vkgen_destroy(dev);
        return NULL;
    }

    VkDescriptorPoolSize poolSize;
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 4096;
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 512;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(dev->device, &dpci, NULL, &dev->descPool) != VK_SUCCESS) {
        *errOut = dupErr("vkCreateDescriptorPool failed");
        vkgen_destroy(dev);
        return NULL;
    }

    if (!ensureStagingCapacity(dev, 4u * 1024u * 1024u, errOut)) {
        vkgen_destroy(dev);
        return NULL;
    }

    if (infoOut) {
        memset(infoOut, 0, sizeof(*infoOut));
        snprintf(infoOut->deviceName, sizeof(infoOut->deviceName), "%s", bestProps.deviceName);
        infoOut->deviceType = (uint32_t)bestProps.deviceType;
        infoOut->apiVersion = bestProps.apiVersion;
        infoOut->subgroupSize = bestSubSize;
        infoOut->hasSubgroupArithmetic = bestSubArith;
        infoOut->hasValidationLayer = useVal ? 1 : 0;
    }
    return dev;
}

static VkDeviceSize alignUp4(VkDeviceSize sz) {
    if (sz < 16) sz = 16;
    return (sz + 3u) & ~(VkDeviceSize)3u;
}

int32_t vkgen_alloc_buffer(VkGenDevice *dev, uint64_t byteSize, char **errOut) {
    if (!dev) {
        *errOut = dupErr("vkgen_alloc_buffer: NULL device");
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
        *errOut = dupErr("SSBO pool exhausted (max=%d buffers)", OBK_VK_MAX_BUFFERS);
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
        *errOut = dupErr("vkCreateBuffer(SSBO %llu bytes) failed", (unsigned long long)aligned);
        return -1;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, slot->buffer, &req);
    uint32_t memType = 0;
    if (!findMemoryType(dev->physicalDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memType)) {
        vkDestroyBuffer(dev->device, slot->buffer, NULL);
        memset(slot, 0, sizeof(*slot));
        *errOut = dupErr("no DEVICE_LOCAL memory type for %llu-byte SSBO", (unsigned long long)aligned);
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
        *errOut = dupErr("vkAllocateMemory(SSBO %llu bytes) failed", (unsigned long long)req.size);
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
        *errOut = dupErr("vkgen_free_buffer: invalid bufferId=%d", bufferId);
        return -1;
    }
    dev->buffers[bufferId].inUse = 0;
    return 0;
}

int32_t vkgen_zero_buffer(VkGenDevice *dev, int32_t bufferId, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = dupErr("vkgen_zero_buffer: invalid bufferId=%d", bufferId);
        return -1;
    }
    VkDeviceSize sz = (byteSize == 0) ? dev->buffers[bufferId].capacity : alignUp4((VkDeviceSize)byteSize);
    if (sz > dev->buffers[bufferId].capacity) sz = dev->buffers[bufferId].capacity;
    VkCommandBuffer cmd;
    if (!runSingleTimeCmd(dev, &cmd, errOut)) return -1;
    vkCmdFillBuffer(cmd, dev->buffers[bufferId].buffer, 0, sz, 0);
    recordComputeBarrier2(cmd);
    return endAndWaitSingleCmd(dev, cmd, errOut) ? 0 : -1;
}

int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = dupErr("vkgen_upload: invalid bufferId=%d", bufferId);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = dupErr("vkgen_upload: size %llu exceeds buffer %d capacity %llu",
                         (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    if (!ensureStagingCapacity(dev, (VkDeviceSize)byteSize, errOut)) return -1;
    memcpy(dev->staging.mapped, src, (size_t)byteSize);

    VkCommandBuffer cmd;
    if (!runSingleTimeCmd(dev, &cmd, errOut)) return -1;
    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = (VkDeviceSize)byteSize;
    vkCmdCopyBuffer(cmd, dev->staging.buffer, dev->buffers[bufferId].buffer, 1, &region);
    recordComputeBarrier2(cmd);
    return endAndWaitSingleCmd(dev, cmd, errOut) ? 0 : -1;
}

int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut) {
    if (!dev || bufferId < 0 || bufferId >= OBK_VK_MAX_BUFFERS || !dev->buffers[bufferId].inUse) {
        *errOut = dupErr("vkgen_download: invalid bufferId=%d", bufferId);
        return -1;
    }
    if (byteSize == 0) return 0;
    if ((VkDeviceSize)byteSize > dev->buffers[bufferId].capacity) {
        *errOut = dupErr("vkgen_download: size %llu exceeds buffer %d capacity %llu",
                         (unsigned long long)byteSize, bufferId, (unsigned long long)dev->buffers[bufferId].capacity);
        return -1;
    }
    if (!ensureStagingCapacity(dev, (VkDeviceSize)byteSize, errOut)) return -1;

    VkCommandBuffer cmd;
    if (!runSingleTimeCmd(dev, &cmd, errOut)) return -1;
    recordComputeBarrier2(cmd);
    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = (VkDeviceSize)byteSize;
    vkCmdCopyBuffer(cmd, dev->buffers[bufferId].buffer, dev->staging.buffer, 1, &region);
    if (!endAndWaitSingleCmd(dev, cmd, errOut)) return -1;

    memcpy(dst, dev->staging.mapped, (size_t)byteSize);
    return 0;
}

static VkDescriptorSetLayout getOrCreateSetLayout(VkGenDevice *dev, uint32_t bindingCount, char **errOut) {
    if (bindingCount > OBK_VK_MAX_BINDINGS) {
        *errOut = dupErr("bindingCount %u > OBK_VK_MAX_BINDINGS (%d)", bindingCount, OBK_VK_MAX_BINDINGS);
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
        *errOut = dupErr("vkCreateDescriptorSetLayout(bindings=%u) failed", bindingCount);
        return VK_NULL_HANDLE;
    }
    dev->layoutCache[bindingCount].bindingCount = bindingCount;
    dev->layoutCache[bindingCount].layout = layout;
    return layout;
}

int32_t vkgen_create_pipeline(VkGenDevice *dev, uint32_t bindingCount, uint32_t pushConstantBytes,
                              const uint32_t *spv, size_t spvWords, char **errOut) {
    if (!dev || !spv || spvWords == 0) {
        *errOut = dupErr("vkgen_create_pipeline: invalid arguments");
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
        *errOut = dupErr("pipeline slots exhausted (max=%d)", OBK_VK_MAX_PIPELINES);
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
        *errOut = dupErr("vkCreatePipelineLayout failed");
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
        *errOut = dupErr("vkCreateShaderModule failed");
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
        *errOut = dupErr("vkCreateComputePipelines failed (VkResult=%d)", (int)r);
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
        *errOut = dupErr("vkgen_submit_batch: invalid arguments");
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
        if (!runSingleTimeCmd(dev, &cmd, errOut)) return -1;

        for (int32_t idx = cursor; idx < sliceEnd; idx++) {
            const VkGenDispatchOp *op = &ops[idx];
            if (op->pipelineId < 0 || op->pipelineId >= OBK_VK_MAX_PIPELINES || !dev->pipelines[op->pipelineId].active) {
                vkEndCommandBuffer(cmd);
                vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                *errOut = dupErr("vkgen_submit_batch: invalid pipelineId=%d", op->pipelineId);
                return -1;
            }
            PipelineSlot *ps = &dev->pipelines[op->pipelineId];
            if ((uint32_t)op->bindingCount != ps->bindingCount) {
                vkEndCommandBuffer(cmd);
                vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                *errOut = dupErr("pipeline %d expects %u bindings, got %d", op->pipelineId, ps->bindingCount, op->bindingCount);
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
                *errOut = dupErr("vkAllocateDescriptorSets failed at op %d", idx);
                return -1;
            }

            VkDescriptorBufferInfo bInfos[OBK_VK_MAX_BINDINGS];
            VkWriteDescriptorSet writes[OBK_VK_MAX_BINDINGS];
            for (int32_t b = 0; b < op->bindingCount; b++) {
                int32_t bid = op->bufferIds[b];
                if (bid < 0 || bid >= OBK_VK_MAX_BUFFERS || !dev->buffers[bid].inUse) {
                    vkEndCommandBuffer(cmd);
                    vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
                    *errOut = dupErr("invalid bufferId=%d at binding %d", bid, b);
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
            recordComputeBarrier2(cmd);
        }

        if (!endAndWaitSingleCmd(dev, cmd, errOut)) return -1;
        cursor = sliceEnd;
    }
    return 0;
}

void vkgen_destroy(VkGenDevice *dev) {
    if (!dev) return;
    if (dev->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev->device);
        for (int i = 0; i < OBK_VK_MAX_PIPELINES; i++) {
            if (dev->pipelines[i].active) {
                if (dev->pipelines[i].pipeline) vkDestroyPipeline(dev->device, dev->pipelines[i].pipeline, NULL);
                if (dev->pipelines[i].pipeLayout) vkDestroyPipelineLayout(dev->device, dev->pipelines[i].pipeLayout, NULL);
            }
        }
        for (int i = 0; i <= OBK_VK_MAX_BINDINGS; i++) {
            if (dev->layoutCache[i].layout) {
                vkDestroyDescriptorSetLayout(dev->device, dev->layoutCache[i].layout, NULL);
            }
        }
        for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
            if (dev->buffers[i].allocated) {
                if (dev->buffers[i].buffer) vkDestroyBuffer(dev->device, dev->buffers[i].buffer, NULL);
                if (dev->buffers[i].memory) vkFreeMemory(dev->device, dev->buffers[i].memory, NULL);
            }
        }
        if (dev->staging.buffer) {
            if (dev->staging.mapped) vkUnmapMemory(dev->device, dev->staging.memory);
            vkDestroyBuffer(dev->device, dev->staging.buffer, NULL);
            vkFreeMemory(dev->device, dev->staging.memory, NULL);
        }
        if (dev->descPool) vkDestroyDescriptorPool(dev->device, dev->descPool, NULL);
        if (dev->cmdPool) vkDestroyCommandPool(dev->device, dev->cmdPool, NULL);
        vkDestroyDevice(dev->device, NULL);
    }
    if (dev->debugMessenger != VK_NULL_HANDLE && dev->pfnDestroyMessenger) {
        dev->pfnDestroyMessenger(dev->instance, dev->debugMessenger, NULL);
    }
    if (dev->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(dev->instance, NULL);
    }
    free(dev);
}
