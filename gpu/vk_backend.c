/* SPDX-License-Identifier: Apache-2.0 */

#include "vk_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

char *vkgen_dup_err(const char *fmt, ...) {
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
    const VkDebugUtilsMessengerCallbackDataEXT *cbPayload,
    void *ownerCtx) {
    (void)messageType;
    VkGenDevice *dev = (VkGenDevice *)ownerCtx;
    if (dev && (severity & (VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT))) {
        dev->validationErrors++;
        if (cbPayload && cbPayload->pMessage) {
            snprintf(dev->lastValidationMsg, sizeof(dev->lastValidationMsg), "%s", cbPayload->pMessage);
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
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = dev->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkResult r = vkAllocateCommandBuffers(dev->device, &cbai, cmdOut);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkAllocateCommandBuffers failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    VkCommandBufferBeginInfo begin;
    memset(&begin, 0, sizeof(begin));
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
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
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    r = vkQueueSubmit(dev->queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) {
        r = vkQueueWaitIdle(dev->queue);
    }
    vkFreeCommandBuffers(dev->device, dev->cmdPool, 1, &cmd);
    if (r != VK_SUCCESS) {
        *errOut = vkgen_dup_err("vkQueueSubmit/WaitIdle failed (VkResult=%d; expected VK_SUCCESS=0)", (int)r);
        return 0;
    }
    return 1;
}

VkGenDevice *vkgen_create(int32_t enableValidation, VkGenDeviceInfo *infoOut, char **errOut) {
    VkGenDevice *dev = (VkGenDevice *)calloc(1, sizeof(VkGenDevice));
    if (!dev) {
        *errOut = vkgen_dup_err("calloc VkGenDevice failed (expected non-NULL)");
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
        *errOut = vkgen_dup_err("vkCreateInstance(Vulkan 1.3) failed (expected VK_SUCCESS)");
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
        *errOut = vkgen_dup_err("vkEnumeratePhysicalDevices returned %u devices (expected >= 1)", devCount);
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
        *errOut = vkgen_dup_err("found 0/%u Vulkan 1.3 compute devices with subgroup arithmetic", devCount);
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
        *errOut = vkgen_dup_err("vkCreateDevice(synchronization2) failed (expected VK_SUCCESS)");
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
        *errOut = vkgen_dup_err("vkCreateCommandPool failed (expected VK_SUCCESS)");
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
        *errOut = vkgen_dup_err("vkCreateDescriptorPool failed (expected VK_SUCCESS)");
        vkgen_destroy(dev);
        return NULL;
    }

    if (!vkgen_ensure_staging(dev, 1024u * 1024u, errOut)) {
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
        vkgen_destroy_staging(dev);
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
