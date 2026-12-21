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
#define OBK_VK_MAX_BUFFERS 256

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
    uint8_t pushData[128];
    uint32_t groupX;
    uint32_t groupY;
    uint32_t groupZ;
} VkGenDispatchOp;

/* vkgen_create initializes an isolated Vulkan 1.3 compute instance and selects
 * the highest-ranked physical device (DISCRETE > INTEGRATED > VIRTUAL > CPU)
 * supporting VK_QUEUE_COMPUTE_BIT and subgroup arithmetic. When enableValidation
 * is non-zero and VK_LAYER_KHRONOS_validation is installed, enables validation
 * and captures validation messages. */
VkGenDevice *vkgen_create(int32_t enableValidation, VkGenDeviceInfo *infoOut, char **errOut);

/* vkgen_destroy waits for device idle and releases all pipelines, buffers,
 * staging ring memory, pools, logical device, debug messenger, and instance. */
void vkgen_destroy(VkGenDevice *dev);

/* vkgen_validation_errors returns the count of validation errors/warnings seen. */
int32_t vkgen_validation_errors(const VkGenDevice *dev);

/* vkgen_alloc_buffer allocates or reuses a device-local SSBO of at least byteSize
 * bytes from the device pool and returns its non-negative bufferId, or -1 on error. */
int32_t vkgen_alloc_buffer(VkGenDevice *dev, uint64_t byteSize, char **errOut);

/* vkgen_free_buffer marks bufferId available in the SSBO pool for reuse. */
int32_t vkgen_free_buffer(VkGenDevice *dev, int32_t bufferId, char **errOut);

/* vkgen_zero_buffer fills [0, byteSize) of bufferId with zeros on the device. */
int32_t vkgen_zero_buffer(VkGenDevice *dev, int32_t bufferId, uint64_t byteSize, char **errOut);

/* vkgen_upload copies byteSize bytes from host src into device-local bufferId
 * via the reusable staging ring buffer. */
int32_t vkgen_upload(VkGenDevice *dev, int32_t bufferId, const void *src, uint64_t byteSize, char **errOut);

/* vkgen_download copies byteSize bytes from device-local bufferId into host dst
 * via the reusable staging ring buffer. */
int32_t vkgen_download(VkGenDevice *dev, int32_t bufferId, void *dst, uint64_t byteSize, char **errOut);

/* vkgen_create_pipeline compiles embedded SPIR-V words into a compute pipeline
 * with bindingCount SSBO bindings (0..bindingCount-1) and pushConstantBytes. */
int32_t vkgen_create_pipeline(VkGenDevice *dev, uint32_t bindingCount, uint32_t pushConstantBytes,
                              const uint32_t *spv, size_t spvWords, char **errOut);

/* vkgen_submit_batch executes opCount compute dispatches with VkMemoryBarrier2
 * compute-to-compute synchronization between dispatches, time-slicing command
 * buffer submissions into chunks of maxOpsPerSlice (<=50 ms TDR budget). */
int32_t vkgen_submit_batch(VkGenDevice *dev, const VkGenDispatchOp *ops, int32_t opCount,
                           int32_t maxOpsPerSlice, char **errOut);

/* vkgen_free_error frees a heap error string allocated by vkgen_*. */
void vkgen_free_error(char *err);

#endif
