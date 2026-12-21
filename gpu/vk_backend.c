/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int rank;
    int family;
    VkPhysicalDeviceProperties props;
    uint32_t subgroupSize;
    int32_t subgroupArith;
} PhysSelection;

char *vkgen_dup_err(const char *fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    char *out = (char *)malloc(strlen(buf) + 1);
    if (out) strcpy(out, buf);
    return out;
}

void vkgen_free_error(char *err) {
    if (err) {
        free(err);
    }
}

int32_t vkgen_validation_errors(const VkGenDevice *dev) {
    if (!dev) return 0;
    return dev->validationErrors;
}

uint64_t vkgen_live_vram_bytes(const VkGenDevice *dev) {
    if (!dev) return 0;
    return (uint64_t)(dev->liveSsboBytes + dev->staging.allocBytes);
}

uint64_t vkgen_peak_vram_bytes(const VkGenDevice *dev) {
    if (!dev) return 0;
    return (uint64_t)dev->peakTotalBytes;
}

void vkgen_update_peak_vram(VkGenDevice *dev) {
    VkDeviceSize cur = dev->liveSsboBytes + dev->staging.allocBytes;
    if (cur > dev->peakTotalBytes) {
        dev->peakTotalBytes = cur;
    }
}

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT *cbPayload,
    void *ownerCtx) {
    (void)messageType;
    VkGenDevice *dev = (VkGenDevice *)ownerCtx;
    VkDebugUtilsMessageSeverityFlagBitsEXT mask =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    if (dev && (severity & mask)) {
        dev->validationErrors++;
        if (cbPayload && cbPayload->pMessage) {
            snprintf(dev->lastValidationMsg, sizeof(dev->lastValidationMsg), "%s", cbPayload->pMessage);
        }
    }
    return VK_FALSE;
}

static int hasLayer(const char *name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceLayerProperties(&count, NULL) != VK_SUCCESS || count == 0) return 0;
    VkLayerProperties *props = (VkLayerProperties *)calloc(count, sizeof(VkLayerProperties));
    if (!props) return 0;
    vkEnumerateInstanceLayerProperties(&count, props);
    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(props[i].layerName, name) == 0) found = 1;
    }
    free(props);
    return found;
}

static int hasInstanceExt(const char *name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(NULL, &count, NULL) != VK_SUCCESS || count == 0) return 0;
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(count, sizeof(VkExtensionProperties));
    if (!exts) return 0;
    vkEnumerateInstanceExtensionProperties(NULL, &count, exts);
    int found = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) found = 1;
    }
    free(exts);
    return found;
}

static int deviceTypeRank(VkPhysicalDeviceType t) {
    if (t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 4;
    if (t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 3;
    if (t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 2;
    if (t == VK_PHYSICAL_DEVICE_TYPE_CPU) return 1;
    return 0;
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
        if (family < 0 && (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) family = (int)i;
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
    int okStage = (subProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    int okArith = (subProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    *arithOut = (okStage && okArith) ? 1 : 0;
}

int vkgen_find_memory_type(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags req, uint32_t *out) {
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

void vkgen_record_barrier2(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep;
    memset(&dep, 0, sizeof(dep));
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

int vkgen_begin_single_cmd(VkGenDevice *dev, VkCommandBuffer *cmdOut, char **errOut) {
    VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL,
                                        dev->cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkResult r = vkAllocateCommandBuffers(dev->device, &cbai, cmdOut);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkAllocateCommandBuffers failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    r = vkBeginCommandBuffer(*cmdOut, &begin);
    if (r != VK_SUCCESS) {
        vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, cmdOut);
        *errOut = vkgen_dup_err("vkBeginCommandBuffer failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    return 1;
}

int vkgen_end_wait_cmd(VkGenDevice *dev, VkCommandBuffer cmd, char **errOut) {
    VkResult r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) {
        vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
        *errOut = vkgen_dup_err("vkEndCommandBuffer failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cmd, 0, NULL};
    r = vkQueueSubmit(dev->queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) r = vkQueueWaitIdle(dev->queue);
    vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkQueueSubmit/WaitIdle failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    return 1;
}

static void initDebugCreateInfo(VkGenDevice *dev, VkDebugUtilsMessengerCreateInfoEXT *dbgCI) {
    memset(dbgCI, 0, sizeof(*dbgCI));
    dbgCI->sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    dbgCI->messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dbgCI->messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    dbgCI->pfnUserCallback = debugCallback;
    dbgCI->pUserData = dev;
}

static int createVulkanInstance(VkGenDevice *dev, int useVal, char **errOut) {
    const char *valLayer = "VK_LAYER_KHRONOS_validation";
    const char *dbgExt = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "oblikovati-generative", 0, NULL, 0, VK_API_VERSION_1_3};
    VkDebugUtilsMessengerCreateInfoEXT dbgCI;
    initDebugCreateInfo(dev, &dbgCI);
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, useVal ? &dbgCI : NULL, 0, &app,
                                useVal ? 1u : 0u, useVal ? &valLayer : NULL, useVal ? 1u : 0u, useVal ? &dbgExt : NULL};
    VkResult r = vkCreateInstance(&ici, NULL, &dev->instance);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateInstance(Vulkan 1.3) failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    if (useVal) {
        PFN_vkCreateDebugUtilsMessengerEXT pfn = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(dev->instance, "vkCreateDebugUtilsMessengerEXT");
        dev->pfnDestroyMessenger = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(dev->instance, "vkDestroyDebugUtilsMessengerEXT");
        if (pfn) pfn(dev->instance, &dbgCI, NULL, &dev->debugMessenger);
    }
    return 1;
}

static void evaluateCandidateDevice(VkGenDevice *dev, VkPhysicalDevice cand, PhysSelection *sel) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(cand, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) return;
    int qf = findComputeQueueFamily(cand);
    uint32_t subSize = 0;
    int32_t subArith = 0;
    querySubgroupSupport(cand, &subSize, &subArith);
    int rank = deviceTypeRank(props.deviceType);
    if (qf >= 0 && subArith && rank > sel->rank) {
        sel->rank = rank;
        sel->family = qf;
        sel->props = props;
        sel->subgroupSize = subSize;
        sel->subgroupArith = subArith;
        dev->physicalDevice = cand;
    }
}

static int selectPhysicalDevice(VkGenDevice *dev, PhysSelection *sel, char **errOut) {
    uint32_t devCount = 0;
    VkResult r = vkEnumeratePhysicalDevices(dev->instance, &devCount, NULL);
    if (r != VK_SUCCESS || devCount == 0) {
        *errOut = vkgen_dup_err("vkEnumeratePhysicalDevices returned count=%u (VkResult=%d; expected count>=1 and VK_SUCCESS=0)", devCount, (int)r);
        return 0;
    }
    VkPhysicalDevice *devs = (VkPhysicalDevice *)calloc(devCount, sizeof(VkPhysicalDevice));
    if (!devs) {
        *errOut = vkgen_dup_err("calloc(%u VkPhysicalDevice) returned NULL (expected non-NULL)", devCount);
        return 0;
    }
    r = vkEnumeratePhysicalDevices(dev->instance, &devCount, devs);
    for (uint32_t i = 0; r == VK_SUCCESS && i < devCount; i++) evaluateCandidateDevice(dev, devs[i], sel);
    free(devs);
    if (r != VK_SUCCESS || sel->family < 0) {
        *errOut = vkgen_dup_err("select Vulkan 1.3 subgroup device failed (count=%u VkResult=%d; expected >=1 device)", devCount, (int)r);
        return 0;
    }
    dev->queueFamily = (uint32_t)sel->family;
    return 1;
}

static int createPools(VkGenDevice *dev, char **errOut) {
    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, dev->queueFamily};
    VkDescriptorPoolSize pSize = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096};
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 512, 1, &pSize};
    VkResult r = vkCreateCommandPool(dev->device, &cpci, NULL, &dev->cmdPool);
    if (r == VK_SUCCESS) r = vkCreateDescriptorPool(dev->device, &dpci, NULL, &dev->descPool);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateCommandPool/DescriptorPool failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
    }
    return r == VK_SUCCESS;
}

static int createLogicalDeviceAndPools(VkGenDevice *dev, char **errOut) {
    VkPhysicalDeviceVulkan13Features feat13;
    memset(&feat13, 0, sizeof(feat13));
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.synchronization2 = VK_TRUE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, dev->queueFamily, 1, &prio};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feat13, 0, 1, &qci, 0, NULL, 0, NULL, NULL};
    VkResult r = vkCreateDevice(dev->physicalDevice, &dci, NULL, &dev->device);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkCreateDevice(synchronization2) failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    vkGetDeviceQueue(dev->device, dev->queueFamily, 0, &dev->queue);
    return createPools(dev, errOut);
}

static void fillDeviceInfo(VkGenDeviceInfo *infoOut, const PhysSelection *sel, int useVal) {
    if (!infoOut) return;
    memset(infoOut, 0, sizeof(*infoOut));
    snprintf(infoOut->deviceName, sizeof(infoOut->deviceName), "%s", sel->props.deviceName);
    infoOut->deviceType = (uint32_t)sel->props.deviceType;
    infoOut->apiVersion = sel->props.apiVersion;
    infoOut->subgroupSize = sel->subgroupSize;
    infoOut->hasSubgroupArithmetic = sel->subgroupArith;
    infoOut->hasValidationLayer = useVal ? 1 : 0;
}

VkGenDevice *vkgen_create(int32_t enableValidation, VkGenDeviceInfo *infoOut, char **errOut) {
    VkGenDevice *dev = (VkGenDevice *)calloc(1, sizeof(VkGenDevice));
    if (!dev) {
        *errOut = vkgen_dup_err("calloc(1, %zu) returned NULL (expected non-NULL VkGenDevice*)", sizeof(VkGenDevice));
        return NULL;
    }
    int useVal = (enableValidation != 0) && hasLayer("VK_LAYER_KHRONOS_validation") &&
                 hasInstanceExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    PhysSelection sel;
    memset(&sel, 0, sizeof(sel));
    sel.rank = -1;
    sel.family = -1;
    if (!createVulkanInstance(dev, useVal, errOut) ||
        !selectPhysicalDevice(dev, &sel, errOut) ||
        !createLogicalDeviceAndPools(dev, errOut) ||
        !vkgen_ensure_staging(dev, 1024u * 1024u, errOut)) {
        vkgen_destroy(dev);
        return NULL;
    }
    fillDeviceInfo(infoOut, &sel, useVal);
    return dev;
}

static void destroyDeviceResources(VkGenDevice *dev) {
    vkDeviceWaitIdle(dev->device);
    for (int i = 0; i < OBK_VK_MAX_PIPELINES; i++) {
        if (dev->pipelines[i].pipeline) vkDestroyPipeline(dev->device, dev->pipelines[i].pipeline, NULL);
        if (dev->pipelines[i].pipeLayout) vkDestroyPipelineLayout(dev->device, dev->pipelines[i].pipeLayout, NULL);
    }
    for (int i = 0; i <= OBK_VK_MAX_BINDINGS; i++) {
        if (dev->layoutCache[i].layout) vkDestroyDescriptorSetLayout(dev->device, dev->layoutCache[i].layout, NULL);
    }
    for (int i = 0; i < OBK_VK_MAX_BUFFERS; i++) {
        if (dev->buffers[i].buffer) vkDestroyBuffer(dev->device, dev->buffers[i].buffer, NULL);
        if (dev->buffers[i].memory) vkFreeMemory(dev->device, dev->buffers[i].memory, NULL);
    }
    vkgen_destroy_staging(dev);
    if (dev->descPool) vkDestroyDescriptorPool(dev->device, dev->descPool, NULL);
    if (dev->cmdPool) vkDestroyCommandPool(dev->device, dev->cmdPool, NULL);
    vkDestroyDevice(dev->device, NULL);
}

void vkgen_destroy(VkGenDevice *dev) {
    if (!dev) return;
    if (dev->device != VK_NULL_HANDLE) {
        destroyDeviceResources(dev);
    }
    if (dev->debugMessenger != VK_NULL_HANDLE && dev->pfnDestroyMessenger) {
        dev->pfnDestroyMessenger(dev->instance, dev->debugMessenger, NULL);
    }
    if (dev->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(dev->instance, NULL);
    }
    free(dev);
}
