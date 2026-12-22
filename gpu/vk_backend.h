/* SPDX-License-Identifier: Apache-2.0 */

/* vk_backend owns the add-in's isolated Vulkan 1.3 compute instance and device
 * (M2-F06 #6). Zero GPU handles cross the host C ABI; all host communication
 * stays JSON over ObkHostCall (ADR-0016). */

#ifndef OBK_GEN_VK_BACKEND_H
#define OBK_GEN_VK_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#define OBK_VK_MAX_BINDINGS 16
#define OBK_VK_MAX_PIPELINES 32
// Each outcome in progress holds its solver levels and manufacturing stages, and several run
// at the same time (#16). Vulkan guarantees 4096 allocations per device.
#define OBK_VK_MAX_BUFFERS 2048
#define OBK_VK_MAX_PUSH_BYTES 128
#define OBK_VK_RING_SLOTS 4

typedef struct VkGenDevice VkGenDevice;

typedef struct {
    char deviceName[256];
    uint32_t deviceType;
    uint32_t apiVersion;
    uint32_t subgroupSize;
    int32_t hasSubgroupArithmetic;
    int32_t hasValidationLayer;
} VkGenDeviceInfo;

typedef struct {
    int32_t pipelineId;
    int32_t bindingCount;
    int32_t bufferIds[OBK_VK_MAX_BINDINGS];
    uint32_t pushBytes;
    uint8_t pushConstants[OBK_VK_MAX_PUSH_BYTES];
    uint32_t groupX;
    uint32_t groupY;
    uint32_t groupZ;
} VkGenDispatchOp;

VkGenDevice *vkgen_create(int32_t enableValidation, VkGenDeviceInfo *infoOut, char **errOut);
void vkgen_destroy(VkGenDevice *dev);
int32_t vkgen_validation_errors(const VkGenDevice *dev);
uint64_t vkgen_live_vram_bytes(const VkGenDevice *dev);
uint64_t vkgen_peak_vram_bytes(const VkGenDevice *dev);
void vkgen_trim_idle_buffers(VkGenDevice *dev);
int32_t vkgen_alloc_buffer(VkGenDevice *dev, uint64_t byteSize, char **errOut);
int32_t vkgen_free_buffer(VkGenDevice *dev, int32_t bufferId, char **errOut);
int32_t vkgen_zero_buffer(VkGenDevice *dev, int32_t bufferId, uint64_t byteSize, char **errOut);
int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut);
int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut);
int32_t vkgen_create_pipeline(VkGenDevice *dev, uint32_t bindingCount, uint32_t pushConstantBytes,
                              const uint32_t *spv, size_t spvWords, char **errOut);
int32_t vkgen_submit_batch(VkGenDevice *dev, const VkGenDispatchOp *ops, int32_t opCount,
                           int32_t maxOpsPerSlice, char **errOut);
void vkgen_free_error(char *err);

#endif
