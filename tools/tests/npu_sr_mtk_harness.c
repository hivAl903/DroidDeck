#define _GNU_SOURCE
#include "npu_sr_mtk.h"
#include "quicksrnet_x2_i8.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t layers;
    uint32_t format;
    uint64_t usage;
    uint32_t stride;
    uint32_t rfu0;
    uint64_t rfu1;
} AHardwareBuffer_Desc;

struct AHardwareBuffer {
    uint64_t bytes;
    uint32_t format;
    uint64_t usage;
};

static int g_ahb_live = 0;

int AHardwareBuffer_allocate(const AHardwareBuffer_Desc *desc, AHardwareBuffer **out) {
    if (!desc || !out || desc->format != 0x21u || desc->width == 0 || desc->height != 1 || desc->layers != 1) return -1;
    AHardwareBuffer *b = calloc(1, sizeof *b);
    if (!b) return -1;
    b->bytes = desc->width;
    b->format = desc->format;
    b->usage = desc->usage;
    g_ahb_live++;
    *out = b;
    return 0;
}

void AHardwareBuffer_release(AHardwareBuffer *buffer) {
    if (!buffer) return;
    g_ahb_live--;
    free(buffer);
}

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

static int test_hwio_to_ohwi(void) {
    int8_t hwio[3 * 3 * 2 * 4];
    int8_t ohwi[4 * 3 * 3 * 2];
    for (int kh = 0; kh < 3; kh++) {
        for (int kw = 0; kw < 3; kw++) {
            for (int ic = 0; ic < 2; ic++) {
                for (int oc = 0; oc < 4; oc++) {
                    int8_t v = (int8_t)(kh * 30 + kw * 10 + ic * 5 + oc - 60);
                    hwio[((kh * 3 + kw) * 2 + ic) * 4 + oc] = v;
                }
            }
        }
    }
    npu_sr_mtk_hwio_to_ohwi(hwio, ohwi, 2, 4);
    for (int oc = 0; oc < 4; oc++) {
        for (int kh = 0; kh < 3; kh++) {
            for (int kw = 0; kw < 3; kw++) {
                for (int ic = 0; ic < 2; ic++) {
                    int8_t expected = hwio[((kh * 3 + kw) * 2 + ic) * 4 + oc];
                    int8_t actual = ohwi[(((oc * 3 + kh) * 3 + kw) * 2) + ic];
                    CHECK(actual == expected, "HWIO to OHWI element mismatch");
                }
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <mock_neuron.so> <mock_nnapi.so>\n", argv[0]);
        return 2;
    }
    const char *neuron_so = argv[1];
    const char *nnapi_so = argv[2];

    if (test_hwio_to_ohwi() != 0) return 1;

    /* 1. No MediaTek libraries and NNAPI without a MediaTek accelerator (e.g. Qualcomm device): unavailable. */
    setenv("MOCK_NNAPI_HAS_MTK", "0", 1);
    setenv("MOCK_NEURON_FAIL_COMPILE", "0", 1);
    npu_sr_mtk_set_test_libs(NULL, nnapi_so);
    CHECK(npu_sr_mtk_available() == 0, "Qualcomm-only NNAPI must not activate MediaTek backend");
    CHECK(npu_sr_mtk_init("/tmp", 128, 72) == NULL, "init must fail when no MediaTek accelerator exists");

    /* 2. Neuron Adapter primary path: builds full QuickSRNet graph, allocates AHB, runs, cleans up. */
    setenv("MOCK_NNAPI_HAS_MTK", "1", 1);
    npu_sr_mtk_set_test_libs(neuron_so, nnapi_so);
    CHECK(npu_sr_mtk_available() == 1, "Neuron adapter must be detected");
    npu_sr_mtk *ctx = npu_sr_mtk_init("/tmp", 128, 72);
    CHECK(ctx != NULL, npu_sr_mtk_last_error());
    CHECK(strcmp(npu_sr_mtk_backend_name(ctx), "MediaTek Neuron") == 0, "expected MediaTek Neuron primary backend");
    CHECK(npu_sr_mtk_ahb(ctx) != NULL, "shared AHardwareBuffer missing");
    CHECK(g_ahb_live == 1, "expected 1 live AHardwareBuffer");

    const uint64_t in_bytes = 128u * 72u * 4u;
    const uint64_t out_off = ((in_bytes + 4095u) & ~(uint64_t)4095u);
    const uint64_t out_bytes = 128u * 72u * 16u;
    double ms = -1.0;
    CHECK(npu_sr_mtk_exec(ctx, in_bytes, out_off, out_bytes, &ms) == 1, npu_sr_mtk_last_error());
    CHECK(ms >= 0.0, "expected non-negative execution time");
    npu_sr_mtk_free(ctx);
    CHECK(g_ahb_live == 0, "AHardwareBuffer leaked after Neuron free");

    /* 3. Neuron compilation failure falls back to NNAPI MediaTek accelerator with burst execution. */
    setenv("MOCK_NEURON_FAIL_COMPILE", "1", 1);
    setenv("MOCK_NNAPI_HAS_MTK", "1", 1);
    npu_sr_mtk_set_test_libs(neuron_so, nnapi_so);
    ctx = npu_sr_mtk_init("/tmp", 160, 90);
    CHECK(ctx != NULL, npu_sr_mtk_last_error());
    CHECK(strcmp(npu_sr_mtk_backend_name(ctx), "MediaTek NNAPI") == 0, "expected NNAPI fallback when Neuron fails");
    CHECK(npu_sr_mtk_ahb(ctx) != NULL, "fallback AHardwareBuffer missing");
    const uint64_t in2 = 160u * 90u * 4u;
    const uint64_t out2_off = ((in2 + 4095u) & ~(uint64_t)4095u);
    const uint64_t out2 = 160u * 90u * 16u;
    ms = -1.0;
    CHECK(npu_sr_mtk_exec(ctx, in2, out2_off, out2, &ms) == 1, npu_sr_mtk_last_error());
    CHECK(ms >= 0.0, "expected non-negative fallback execution time");
    npu_sr_mtk_free(ctx);
    CHECK(g_ahb_live == 0, "AHardwareBuffer leaked after NNAPI fallback free");

    /* 4. NNAPI-only path (no Neuron library). */
    npu_sr_mtk_set_test_libs(NULL, nnapi_so);
    CHECK(npu_sr_mtk_available() == 1, "NNAPI MediaTek accelerator must be detected without Neuron library");
    ctx = npu_sr_mtk_init("/tmp", 64, 64);
    CHECK(ctx != NULL, npu_sr_mtk_last_error());
    CHECK(strcmp(npu_sr_mtk_backend_name(ctx), "MediaTek NNAPI") == 0, "expected MediaTek NNAPI backend");
    npu_sr_mtk_free(ctx);
    CHECK(g_ahb_live == 0, "AHardwareBuffer leaked after NNAPI-only free");

    /* 5. Neuron per-channel quant fallback + AHB retry without GPU_DATA_BUFFER. */
    setenv("MOCK_NEURON_FAIL_COMPILE", "0", 1);
    setenv("MOCK_NEURON_FAIL_SYMM_PC", "1", 1);
    setenv("MOCK_NEURON_REJECT_GPU_AHB", "1", 1);
    setenv("MOCK_NNAPI_HAS_MTK", "0", 1);
    npu_sr_mtk_set_test_libs(neuron_so, nnapi_so);
    ctx = npu_sr_mtk_init("/tmp", 96, 54);
    CHECK(ctx != NULL, npu_sr_mtk_last_error());
    CHECK(strcmp(npu_sr_mtk_backend_name(ctx), "MediaTek Neuron") == 0, "expected Neuron backend with fallbacks");
    CHECK(g_ahb_live == 1, "expected 1 live AHardwareBuffer after GPU-usage retry");
    npu_sr_mtk_free(ctx);
    CHECK(g_ahb_live == 0, "AHardwareBuffer leaked after fallback free");

    puts("PASS");
    return 0;
}
