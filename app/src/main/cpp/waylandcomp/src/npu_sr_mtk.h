#ifndef NPU_SR_MTK_H
#define NPU_SR_MTK_H

#include <stddef.h>
#include <stdint.h>

typedef struct AHardwareBuffer AHardwareBuffer;
typedef struct npu_sr_mtk npu_sr_mtk;

int npu_sr_mtk_available(void);
npu_sr_mtk *npu_sr_mtk_init(const char *cache_dir, int w, int h);
int npu_sr_mtk_exec(npu_sr_mtk *ctx, uint64_t in_bytes, uint64_t out_offset, uint64_t out_bytes, double *out_ms);
AHardwareBuffer *npu_sr_mtk_ahb(const npu_sr_mtk *ctx);
int npu_sr_mtk_dmabuf_fd(const npu_sr_mtk *ctx);
void npu_sr_mtk_free(npu_sr_mtk *ctx);
const char *npu_sr_mtk_last_error(void);
const char *npu_sr_mtk_backend_name(const npu_sr_mtk *ctx);

/* Conv2D weights in quicksrnet_x2_i8.h are HWIO [3,3,in,out]; Neuron/NNAPI require OHWI [out,3,3,in]. */
void npu_sr_mtk_hwio_to_ohwi(const int8_t *hwio, int8_t *ohwi, int in_c, int out_c);

#ifdef NPU_SR_MTK_TESTING
void npu_sr_mtk_set_test_libs(const char *neuron_path, const char *nnapi_path);
#endif

#endif
