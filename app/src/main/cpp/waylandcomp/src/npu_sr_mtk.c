#define _GNU_SOURCE
#include "npu_sr_mtk.h"

#include "quicksrnet_x2_i8.h"

#include <ctype.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#else
#define AHARDWAREBUFFER_FORMAT_BLOB 0x21u
#define AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN (3ULL << 0)
#define AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN (3ULL << 4)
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
int AHardwareBuffer_allocate(const AHardwareBuffer_Desc *desc, AHardwareBuffer **out);
void AHardwareBuffer_release(AHardwareBuffer *buffer);
#endif

#define PAGE_ALIGN(n) (((uint64_t)(n) + 4095u) & ~(uint64_t)4095u)
#define AHB_USAGE_GPU_DATA_BUFFER (1ULL << 24)

/* Shared ABI constants across Android NNAPI (NeuralNetworks.h) and MediaTek Neuron USDK Adapter. */
enum {
    MTK_NO_ERROR = 0,
    MTK_OPERAND_INT32 = 1,
    MTK_OPERAND_TENSOR_INT32 = 4,
    MTK_OPERAND_TENSOR_QUANT8_ASYMM = 5,
    MTK_OPERAND_TENSOR_QUANT8_SYMM_PER_CHANNEL = 11,
    MTK_OP_CONV_2D = 3,
    MTK_OP_DEPTH_TO_SPACE = 5,
    MTK_FUSED_NONE = 0,
    MTK_PREFER_SUSTAINED_SPEED = 2,
    MTK_PRIORITY_HIGH = 110,
    MTK_DEVICE_ACCELERATOR = 4,
    MTK_CACHE_TOKEN_SIZE = 32,
};

typedef struct {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t *dimensions;
    float scale;
    int32_t zeroPoint;
} mtk_operand_type;

typedef struct {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float *scales;
} mtk_symm_per_channel_quant_params;

typedef struct {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float *scales;
    uint32_t zeroPointCount;
    const int32_t *zeroPoints;
} mtk_per_channel_quant_params;

struct mtk_api {
    int loaded;
    int is_neuron;
    const char *name;
    void *lib;
    int (*model_create)(void **model);
    void (*model_free)(void *model);
    int (*model_add_operand)(void *model, const mtk_operand_type *type);
    int (*model_set_operand_value)(void *model, int32_t index, const void *buffer, size_t length);
    int (*model_set_symm_per_channel)(void *model, int32_t index, const mtk_symm_per_channel_quant_params *params);
    int (*model_set_per_channel)(void *model, int32_t index, const mtk_per_channel_quant_params *params);
    int (*model_add_operation)(void *model, int32_t type, uint32_t in_count, const uint32_t *ins,
                               uint32_t out_count, const uint32_t *outs);
    int (*model_identify_io)(void *model, uint32_t in_count, const uint32_t *ins,
                             uint32_t out_count, const uint32_t *outs);
    int (*model_finish)(void *model);
    int (*compilation_create)(void *model, void **compilation);
    int (*compilation_create_for_devices)(void *model, const void *const *devices, uint32_t num_devices,
                                          void **compilation);
    void (*compilation_free)(void *compilation);
    int (*compilation_set_preference)(void *compilation, int32_t preference);
    int (*compilation_set_priority)(void *compilation, int32_t priority);
    int (*compilation_set_caching)(void *compilation, const char *cache_dir, const uint8_t *token);
    int (*compilation_finish)(void *compilation);
    int (*memory_create_from_ahwb)(const AHardwareBuffer *ahwb, void **memory);
    void (*memory_free)(void *memory);
    int (*execution_create)(void *compilation, void **execution);
    void (*execution_free)(void *execution);
    int (*execution_set_input_from_memory)(void *execution, int32_t index, const mtk_operand_type *type,
                                           const void *memory, size_t offset, size_t length);
    int (*execution_set_output_from_memory)(void *execution, int32_t index, const mtk_operand_type *type,
                                            const void *memory, size_t offset, size_t length);
    int (*execution_compute)(void *execution);
    int (*burst_create)(void *compilation, void **burst);
    void (*burst_free)(void *burst);
    int (*execution_burst_compute)(void *execution, void *burst);
    int (*get_device_count)(uint32_t *num_devices);
    int (*get_device)(uint32_t dev_index, void **device);
    int (*device_get_name)(const void *device, const char **name);
    int (*device_get_type)(const void *device, int32_t *type);
};

struct npu_sr_mtk {
    struct mtk_api api;
    void *model;
    void *compilation;
    void *burst;
    void *memory;
    AHardwareBuffer *ahb;
    int8_t *weights[QSR_LAYERS];
};

static pthread_mutex_t g_probe_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_probed;
static struct mtk_api g_neuron;
static struct mtk_api g_nnapi;
static void *g_nnapi_device;

#ifdef NPU_SR_MTK_TESTING
static char g_test_neuron_lib[512];
static char g_test_nnapi_lib[512];
#endif

static _Thread_local char g_err[256];

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

const char *npu_sr_mtk_last_error(void) {
    return g_err[0] ? g_err : "unknown MediaTek APU error";
}

const char *npu_sr_mtk_backend_name(const npu_sr_mtk *ctx) {
    return (ctx && ctx->api.name) ? ctx->api.name : "none";
}

AHardwareBuffer *npu_sr_mtk_ahb(const npu_sr_mtk *ctx) {
    return ctx ? ctx->ahb : NULL;
}

/* Android native_handle_t ABI: version, numFds, numInts, followed by numFds file descriptors. */
struct mtk_native_handle {
    int version;
    int num_fds;
    int num_ints;
    int data[1];
};

int npu_sr_mtk_dmabuf_fd(const npu_sr_mtk *ctx) {
    if (!ctx || !ctx->ahb) return -1;
    typedef const struct mtk_native_handle *(*get_handle_fn)(const AHardwareBuffer *);
    static get_handle_fn get_handle;
    static int looked_up;
    if (!looked_up) {
        *(void **)(&get_handle) = dlsym(RTLD_DEFAULT, "AHardwareBuffer_getNativeHandle");
        looked_up = 1;
    }
    if (!get_handle) return -1;
    const struct mtk_native_handle *h = get_handle(ctx->ahb);
    return (h && h->num_fds > 0 && h->data[0] >= 0) ? h->data[0] : -1;
}

static uint64_t in_size(int w, int h) { return PAGE_ALIGN((uint64_t)w * (uint64_t)h * 4u); }
static uint64_t out_size(int w, int h) { return PAGE_ALIGN((uint64_t)w * (uint64_t)h * 16u); }

static double ms_between(const struct timespec *a, const struct timespec *b) {
    return (double)(b->tv_sec - a->tv_sec) * 1e3 + (double)(b->tv_nsec - a->tv_nsec) / 1e6;
}

static int str_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || !needle[0]) return 0;
    const size_t nlen = strlen(needle);
    for (const char *p = haystack; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

static int is_mtk_nnapi_accelerator(const char *name, int32_t type) {
    if (!name || type != MTK_DEVICE_ACCELERATOR) return 0;
    if (str_contains_ci(name, "nnapi-reference")) return 0;
    return str_contains_ci(name, "neuron") || str_contains_ci(name, "mtk") ||
           str_contains_ci(name, "mediatek") || str_contains_ci(name, "mdla") ||
           str_contains_ci(name, "apu");
}

#define LOAD_REQ(lib, dst, sym, missing_out)    \
    do {                                        \
        *(void **)(&(dst)) = dlsym((lib), sym); \
        if (!(dst)) {                           \
            if (missing_out) *(missing_out) = sym; \
            return 0;                           \
        }                                       \
    } while (0)

#define LOAD_OPT(lib, dst, sym)                 \
    do {                                        \
        *(void **)(&(dst)) = dlsym((lib), sym); \
    } while (0)

static int bind_neuron_symbols(void *lib, struct mtk_api *api, const char **missing) {
    LOAD_REQ(lib, api->model_create, "NeuronModel_create", missing);
    LOAD_REQ(lib, api->model_free, "NeuronModel_free", missing);
    LOAD_REQ(lib, api->model_add_operand, "NeuronModel_addOperand", missing);
    LOAD_REQ(lib, api->model_set_operand_value, "NeuronModel_setOperandValue", missing);
    LOAD_REQ(lib, api->model_set_symm_per_channel, "NeuronModel_setOperandSymmPerChannelQuantParams", missing);
    LOAD_OPT(lib, api->model_set_per_channel, "NeuronModel_setOperandPerChannelQuantParams");
    LOAD_REQ(lib, api->model_add_operation, "NeuronModel_addOperation", missing);
    LOAD_REQ(lib, api->model_identify_io, "NeuronModel_identifyInputsAndOutputs", missing);
    LOAD_REQ(lib, api->model_finish, "NeuronModel_finish", missing);
    LOAD_REQ(lib, api->compilation_create, "NeuronCompilation_create", missing);
    LOAD_REQ(lib, api->compilation_free, "NeuronCompilation_free", missing);
    LOAD_OPT(lib, api->compilation_set_preference, "NeuronCompilation_setPreference");
    LOAD_OPT(lib, api->compilation_set_priority, "NeuronCompilation_setPriority");
    LOAD_OPT(lib, api->compilation_set_caching, "NeuronCompilation_setCaching");
    LOAD_REQ(lib, api->compilation_finish, "NeuronCompilation_finish", missing);
    LOAD_REQ(lib, api->memory_create_from_ahwb, "NeuronMemory_createFromAHardwareBuffer", missing);
    LOAD_REQ(lib, api->memory_free, "NeuronMemory_free", missing);
    LOAD_REQ(lib, api->execution_create, "NeuronExecution_create", missing);
    LOAD_REQ(lib, api->execution_free, "NeuronExecution_free", missing);
    LOAD_REQ(lib, api->execution_set_input_from_memory, "NeuronExecution_setInputFromMemory", missing);
    LOAD_REQ(lib, api->execution_set_output_from_memory, "NeuronExecution_setOutputFromMemory", missing);
    LOAD_REQ(lib, api->execution_compute, "NeuronExecution_compute", missing);
    return 1;
}

static int bind_nnapi_symbols(void *lib, struct mtk_api *api, const char **missing) {
    LOAD_REQ(lib, api->model_create, "ANeuralNetworksModel_create", missing);
    LOAD_REQ(lib, api->model_free, "ANeuralNetworksModel_free", missing);
    LOAD_REQ(lib, api->model_add_operand, "ANeuralNetworksModel_addOperand", missing);
    LOAD_REQ(lib, api->model_set_operand_value, "ANeuralNetworksModel_setOperandValue", missing);
    LOAD_REQ(lib, api->model_set_symm_per_channel, "ANeuralNetworksModel_setOperandSymmPerChannelQuantParams", missing);
    LOAD_REQ(lib, api->model_add_operation, "ANeuralNetworksModel_addOperation", missing);
    LOAD_REQ(lib, api->model_identify_io, "ANeuralNetworksModel_identifyInputsAndOutputs", missing);
    LOAD_REQ(lib, api->model_finish, "ANeuralNetworksModel_finish", missing);
    LOAD_REQ(lib, api->compilation_create_for_devices, "ANeuralNetworksCompilation_createForDevices", missing);
    LOAD_REQ(lib, api->compilation_free, "ANeuralNetworksCompilation_free", missing);
    LOAD_OPT(lib, api->compilation_set_preference, "ANeuralNetworksCompilation_setPreference");
    LOAD_OPT(lib, api->compilation_set_priority, "ANeuralNetworksCompilation_setPriority");
    LOAD_OPT(lib, api->compilation_set_caching, "ANeuralNetworksCompilation_setCaching");
    LOAD_REQ(lib, api->compilation_finish, "ANeuralNetworksCompilation_finish", missing);
    LOAD_REQ(lib, api->memory_create_from_ahwb, "ANeuralNetworksMemory_createFromAHardwareBuffer", missing);
    LOAD_REQ(lib, api->memory_free, "ANeuralNetworksMemory_free", missing);
    LOAD_REQ(lib, api->execution_create, "ANeuralNetworksExecution_create", missing);
    LOAD_REQ(lib, api->execution_free, "ANeuralNetworksExecution_free", missing);
    LOAD_REQ(lib, api->execution_set_input_from_memory, "ANeuralNetworksExecution_setInputFromMemory", missing);
    LOAD_REQ(lib, api->execution_set_output_from_memory, "ANeuralNetworksExecution_setOutputFromMemory", missing);
    LOAD_REQ(lib, api->execution_compute, "ANeuralNetworksExecution_compute", missing);
    LOAD_OPT(lib, api->burst_create, "ANeuralNetworksBurst_create");
    LOAD_OPT(lib, api->burst_free, "ANeuralNetworksBurst_free");
    LOAD_OPT(lib, api->execution_burst_compute, "ANeuralNetworksExecution_burstCompute");
    LOAD_REQ(lib, api->get_device_count, "ANeuralNetworks_getDeviceCount", missing);
    LOAD_REQ(lib, api->get_device, "ANeuralNetworks_getDevice", missing);
    LOAD_REQ(lib, api->device_get_name, "ANeuralNetworksDevice_getName", missing);
    LOAD_REQ(lib, api->device_get_type, "ANeuralNetworksDevice_getType", missing);
    return 1;
}

extern void droiddeck_log(const char *tag, const char *fmt, ...) __attribute__((weak));

static void load_neuron_locked(void) {
#ifdef NPU_SR_MTK_TESTING
    const char *candidates[2] = {g_test_neuron_lib[0] ? g_test_neuron_lib : NULL, NULL};
#else
    static const char *const candidates[] = {
        "libneuronusdk_adapter.10.mtk.so",
        "libneuronusdk_adapter.9.mtk.so",
        "libneuronusdk_adapter.8.mtk.so",
        "libneuronusdk_adapter.mtk.so",
        "libneuron_adapter_mgvi.so",
        "libneuron_adapter.so",
        NULL,
    };
#endif
    for (int i = 0; candidates[i]; i++) {
        void *lib = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (!lib) continue;
        struct mtk_api api = {0};
        const char *missing = NULL;
        if (bind_neuron_symbols(lib, &api, &missing)) {
            api.loaded = 1;
            api.is_neuron = 1;
            api.name = "MediaTek Neuron";
            api.lib = lib;
            g_neuron = api;
            if (droiddeck_log) droiddeck_log("effects", "NPU upscaler: loaded %s", candidates[i]);
            return;
        }
        if (droiddeck_log)
            droiddeck_log("effects", "NPU upscaler: %s missing symbol %s", candidates[i], missing ? missing : "?");
        dlclose(lib);
    }
}

static void load_nnapi_locked(void) {
#ifdef NPU_SR_MTK_TESTING
    if (!g_test_nnapi_lib[0]) return;
    void *lib = dlopen(g_test_nnapi_lib, RTLD_NOW | RTLD_LOCAL);
#else
    void *lib = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!lib) return;
    struct mtk_api api = {0};
    const char *missing = NULL;
    if (!bind_nnapi_symbols(lib, &api, &missing)) {
        if (droiddeck_log)
            droiddeck_log("effects", "NPU upscaler: NNAPI missing symbol %s", missing ? missing : "?");
        dlclose(lib);
        return;
    }
    uint32_t count = 0;
    if (api.get_device_count(&count) != MTK_NO_ERROR || count == 0) {
        dlclose(lib);
        return;
    }
    void *picked = NULL;
    const char *picked_name = NULL;
    for (uint32_t i = 0; i < count; i++) {
        void *dev = NULL;
        const char *name = NULL;
        int32_t type = 0;
        if (api.get_device(i, &dev) != MTK_NO_ERROR || !dev) continue;
        if (api.device_get_type(dev, &type) != MTK_NO_ERROR) continue;
        if (api.device_get_name(dev, &name) != MTK_NO_ERROR) continue;
        if (droiddeck_log) droiddeck_log("effects", "NPU upscaler: NNAPI device[%u]=%s type=%d", i, name ? name : "?", type);
        if (!picked && is_mtk_nnapi_accelerator(name, type)) {
            picked = dev;
            picked_name = name;
        }
    }
    if (!picked) {
        dlclose(lib);
        return;
    }
    if (droiddeck_log) droiddeck_log("effects", "NPU upscaler: selected NNAPI device %s", picked_name ? picked_name : "?");
    api.loaded = 1;
    api.is_neuron = 0;
    api.name = "MediaTek NNAPI";
    api.lib = lib;
    g_nnapi = api;
    g_nnapi_device = picked;
}

static void ensure_probed_locked(void) {
    if (g_probed) return;
    g_probed = 1;
    load_neuron_locked();
    load_nnapi_locked();
}

#ifdef NPU_SR_MTK_TESTING
void npu_sr_mtk_set_test_libs(const char *neuron_path, const char *nnapi_path) {
    pthread_mutex_lock(&g_probe_mu);
    if (g_neuron.lib) dlclose(g_neuron.lib);
    if (g_nnapi.lib) dlclose(g_nnapi.lib);
    memset(&g_neuron, 0, sizeof g_neuron);
    memset(&g_nnapi, 0, sizeof g_nnapi);
    g_nnapi_device = NULL;
    g_probed = 0;
    snprintf(g_test_neuron_lib, sizeof g_test_neuron_lib, "%s", neuron_path ? neuron_path : "");
    snprintf(g_test_nnapi_lib, sizeof g_test_nnapi_lib, "%s", nnapi_path ? nnapi_path : "");
    pthread_mutex_unlock(&g_probe_mu);
}
#endif

int npu_sr_mtk_available(void) {
    pthread_mutex_lock(&g_probe_mu);
    ensure_probed_locked();
    const int avail = g_neuron.loaded || (g_nnapi.loaded && g_nnapi_device != NULL);
    pthread_mutex_unlock(&g_probe_mu);
    return avail;
}

void npu_sr_mtk_hwio_to_ohwi(const int8_t *hwio, int8_t *ohwi, int in_c, int out_c) {
    for (int oc = 0; oc < out_c; oc++) {
        for (int kh = 0; kh < 3; kh++) {
            for (int kw = 0; kw < 3; kw++) {
                for (int ic = 0; ic < in_c; ic++) {
                    const size_t src = ((size_t)(kh * 3 + kw) * (size_t)in_c + (size_t)ic) * (size_t)out_c + (size_t)oc;
                    const size_t dst = (((size_t)oc * 3u + (size_t)kh) * 3u + (size_t)kw) * (size_t)in_c + (size_t)ic;
                    ohwi[dst] = hwio[src];
                }
            }
        }
    }
}

static int add_operand(const struct mtk_api *api, void *model, const mtk_operand_type *type, uint32_t *next_idx) {
    const int rc = api->model_add_operand(model, type);
    if (rc != MTK_NO_ERROR) return rc;
    (*next_idx)++;
    return MTK_NO_ERROR;
}

static int add_scalar_i32(const struct mtk_api *api, void *model, int32_t value, uint32_t *next_idx, uint32_t *out_idx) {
    const mtk_operand_type t = {.type = MTK_OPERAND_INT32, .dimensionCount = 0, .dimensions = NULL, .scale = 0.0f, .zeroPoint = 0};
    const uint32_t idx = *next_idx;
    int rc = add_operand(api, model, &t, next_idx);
    if (rc != MTK_NO_ERROR) return rc;
    rc = api->model_set_operand_value(model, (int32_t)idx, &value, sizeof value);
    if (rc != MTK_NO_ERROR) return rc;
    *out_idx = idx;
    return MTK_NO_ERROR;
}

static AHardwareBuffer *alloc_shared_blob(uint64_t total_bytes, int gpu_usage) {
    AHardwareBuffer_Desc desc;
    memset(&desc, 0, sizeof desc);
    desc.width = (uint32_t)total_bytes;
    desc.height = 1;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                 (gpu_usage ? AHB_USAGE_GPU_DATA_BUFFER : 0ULL);
    AHardwareBuffer *ahb = NULL;
    if (AHardwareBuffer_allocate(&desc, &ahb) != 0) ahb = NULL;
    return ahb;
}

static npu_sr_mtk *build_with_api(const struct mtk_api *api, const void *nnapi_device, const char *cache_dir, int w, int h) {
    static const float UNORM8 = 1.0f / 255.0f;
    npu_sr_mtk *ctx = calloc(1, sizeof *ctx);
    if (!ctx) {
        set_err("out of memory");
        return NULL;
    }
    ctx->api = *api;

    int rc = api->model_create(&ctx->model);
    if (rc != MTK_NO_ERROR || !ctx->model) {
        set_err("%s model_create failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    uint32_t next_op = 0;
    const uint32_t in_dims[4] = {1u, (uint32_t)h, (uint32_t)w, (uint32_t)qsr_layers[0].in};
    const mtk_operand_type in_type = {
        .type = MTK_OPERAND_TENSOR_QUANT8_ASYMM,
        .dimensionCount = 4,
        .dimensions = in_dims,
        .scale = UNORM8,
        .zeroPoint = 0,
    };
    const uint32_t in_op = next_op;
    if ((rc = add_operand(api, ctx->model, &in_type, &next_op)) != MTK_NO_ERROR) {
        set_err("%s add input operand failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    uint32_t sc_zero = 0, sc_one = 0, sc_two = 0;
    if ((rc = add_scalar_i32(api, ctx->model, MTK_FUSED_NONE, &next_op, &sc_zero)) != MTK_NO_ERROR ||
        (rc = add_scalar_i32(api, ctx->model, 1, &next_op, &sc_one)) != MTK_NO_ERROR ||
        (rc = add_scalar_i32(api, ctx->model, 2, &next_op, &sc_two)) != MTK_NO_ERROR) {
        set_err("%s add scalar operand failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    uint32_t prev = in_op;
    for (int i = 0; i < QSR_LAYERS; i++) {
        const struct qsr_layer *l = &qsr_layers[i];
        const uint32_t in_c = (uint32_t)l->in;
        const uint32_t out_c = (uint32_t)l->out;
        const size_t w_bytes = (size_t)out_c * 3u * 3u * (size_t)in_c;
        ctx->weights[i] = malloc(w_bytes);
        if (!ctx->weights[i]) {
            set_err("out of memory");
            npu_sr_mtk_free(ctx);
            return NULL;
        }
        npu_sr_mtk_hwio_to_ohwi(l->weights, ctx->weights[i], l->in, l->out);

        const uint32_t w_dims[4] = {out_c, 3u, 3u, in_c};
        const mtk_operand_type w_type = {
            .type = MTK_OPERAND_TENSOR_QUANT8_SYMM_PER_CHANNEL,
            .dimensionCount = 4,
            .dimensions = w_dims,
            .scale = 0.0f,
            .zeroPoint = 0,
        };
        const uint32_t w_op = next_op;
        if ((rc = add_operand(api, ctx->model, &w_type, &next_op)) != MTK_NO_ERROR) {
            set_err("%s add filter %d failed (%d)", api->name, i, rc);
            npu_sr_mtk_free(ctx);
            return NULL;
        }
        const mtk_symm_per_channel_quant_params qp = {
            .channelDim = 0,
            .scaleCount = out_c,
            .scales = l->scales,
        };
        rc = api->model_set_symm_per_channel(ctx->model, (int32_t)w_op, &qp);
        if (rc != MTK_NO_ERROR && api->model_set_per_channel) {
            int32_t *zps = calloc(out_c, sizeof(int32_t));
            if (zps) {
                const mtk_per_channel_quant_params gqp = {
                    .channelDim = 0,
                    .scaleCount = out_c,
                    .scales = l->scales,
                    .zeroPointCount = out_c,
                    .zeroPoints = zps,
                };
                rc = api->model_set_per_channel(ctx->model, (int32_t)w_op, &gqp);
                free(zps);
            }
        }
        if (rc != MTK_NO_ERROR ||
            (rc = api->model_set_operand_value(ctx->model, (int32_t)w_op, ctx->weights[i], w_bytes)) != MTK_NO_ERROR) {
            set_err("%s set filter %d failed (%d)", api->name, i, rc);
            npu_sr_mtk_free(ctx);
            return NULL;
        }

        const uint32_t b_dims[1] = {out_c};
        const mtk_operand_type b_type = {
            .type = MTK_OPERAND_TENSOR_INT32,
            .dimensionCount = 1,
            .dimensions = b_dims,
            .scale = 0.0f,
            .zeroPoint = 0,
        };
        const uint32_t b_op = next_op;
        if ((rc = add_operand(api, ctx->model, &b_type, &next_op)) != MTK_NO_ERROR ||
            (rc = api->model_set_operand_value(ctx->model, (int32_t)b_op, l->bias, (size_t)out_c * sizeof(int32_t))) != MTK_NO_ERROR) {
            set_err("%s set bias %d failed (%d)", api->name, i, rc);
            npu_sr_mtk_free(ctx);
            return NULL;
        }

        const uint32_t o_dims[4] = {1u, (uint32_t)h, (uint32_t)w, out_c};
        const mtk_operand_type o_type = {
            .type = MTK_OPERAND_TENSOR_QUANT8_ASYMM,
            .dimensionCount = 4,
            .dimensions = o_dims,
            .scale = UNORM8,
            .zeroPoint = 0,
        };
        const uint32_t out_op = next_op;
        if ((rc = add_operand(api, ctx->model, &o_type, &next_op)) != MTK_NO_ERROR) {
            set_err("%s add conv output %d failed (%d)", api->name, i, rc);
            npu_sr_mtk_free(ctx);
            return NULL;
        }

        const uint32_t conv_ins[10] = {prev, w_op, b_op, sc_one, sc_one, sc_one, sc_one, sc_one, sc_one, sc_zero};
        if ((rc = api->model_add_operation(ctx->model, MTK_OP_CONV_2D, 10, conv_ins, 1, &out_op)) != MTK_NO_ERROR) {
            set_err("%s add conv %d failed (%d)", api->name, i, rc);
            npu_sr_mtk_free(ctx);
            return NULL;
        }
        prev = out_op;
    }

    const uint32_t final_dims[4] = {1u, (uint32_t)h * 2u, (uint32_t)w * 2u, 4u};
    const mtk_operand_type final_type = {
        .type = MTK_OPERAND_TENSOR_QUANT8_ASYMM,
        .dimensionCount = 4,
        .dimensions = final_dims,
        .scale = UNORM8,
        .zeroPoint = 0,
    };
    const uint32_t final_op = next_op;
    if ((rc = add_operand(api, ctx->model, &final_type, &next_op)) != MTK_NO_ERROR) {
        set_err("%s add output operand failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    const uint32_t d2s_ins[2] = {prev, sc_two};
    if ((rc = api->model_add_operation(ctx->model, MTK_OP_DEPTH_TO_SPACE, 2, d2s_ins, 1, &final_op)) != MTK_NO_ERROR) {
        set_err("%s add depth_to_space failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    if ((rc = api->model_identify_io(ctx->model, 1, &in_op, 1, &final_op)) != MTK_NO_ERROR ||
        (rc = api->model_finish(ctx->model)) != MTK_NO_ERROR) {
        set_err("%s model_finish failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    if (api->is_neuron) {
        rc = api->compilation_create(ctx->model, &ctx->compilation);
    } else {
        const void *devs[1] = {nnapi_device};
        rc = api->compilation_create_for_devices(ctx->model, devs, 1, &ctx->compilation);
    }
    if (rc != MTK_NO_ERROR || !ctx->compilation) {
        set_err("%s compilation_create failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    if (api->compilation_set_preference) api->compilation_set_preference(ctx->compilation, MTK_PREFER_SUSTAINED_SPEED);
    if (api->compilation_set_priority) api->compilation_set_priority(ctx->compilation, MTK_PRIORITY_HIGH);
    if (api->compilation_set_caching && cache_dir && cache_dir[0]) {
        uint8_t token[MTK_CACHE_TOKEN_SIZE] = {0};
        snprintf((char *)token, sizeof token, "dd-qsr2-%c-%dx%d", api->is_neuron ? 'n' : 'a', w, h);
        api->compilation_set_caching(ctx->compilation, cache_dir, token);
    }

    if ((rc = api->compilation_finish(ctx->compilation)) != MTK_NO_ERROR) {
        set_err("%s compilation_finish failed (%d)", api->name, rc);
        npu_sr_mtk_free(ctx);
        return NULL;
    }

    const uint64_t total_bytes = in_size(w, h) + out_size(w, h);
    ctx->ahb = alloc_shared_blob(total_bytes, 1);
    if (ctx->ahb) {
        rc = api->memory_create_from_ahwb(ctx->ahb, &ctx->memory);
        if (rc != MTK_NO_ERROR || !ctx->memory) {
            AHardwareBuffer_release(ctx->ahb);
            ctx->ahb = NULL;
            ctx->memory = NULL;
        }
    }
    if (!ctx->ahb) {
        ctx->ahb = alloc_shared_blob(total_bytes, 0);
        if (!ctx->ahb) {
            set_err("%s AHardwareBuffer allocate failed", api->name);
            npu_sr_mtk_free(ctx);
            return NULL;
        }
        if ((rc = api->memory_create_from_ahwb(ctx->ahb, &ctx->memory)) != MTK_NO_ERROR || !ctx->memory) {
            set_err("%s memory_create_from_ahwb failed (%d)", api->name, rc);
            npu_sr_mtk_free(ctx);
            return NULL;
        }
    }

    if (!api->is_neuron && api->burst_create) {
        if (api->burst_create(ctx->compilation, &ctx->burst) != MTK_NO_ERROR) ctx->burst = NULL;
    }

    g_err[0] = '\0';
    return ctx;
}

npu_sr_mtk *npu_sr_mtk_init(const char *cache_dir, int w, int h) {
    if (w <= 0 || h <= 0) {
        set_err("invalid dimensions %dx%d", w, h);
        return NULL;
    }
    pthread_mutex_lock(&g_probe_mu);
    ensure_probed_locked();
    const struct mtk_api neuron = g_neuron;
    const struct mtk_api nnapi = g_nnapi;
    const void *nnapi_device = g_nnapi_device;
    pthread_mutex_unlock(&g_probe_mu);

    if (neuron.loaded) {
        npu_sr_mtk *ctx = build_with_api(&neuron, NULL, cache_dir, w, h);
        if (ctx) return ctx;
        if (droiddeck_log)
            droiddeck_log("effects", "NPU upscaler: %s%s", g_err,
                          (nnapi.loaded && nnapi_device) ? "; trying NNAPI" : "");
    }
    if (nnapi.loaded && nnapi_device) {
        npu_sr_mtk *ctx = build_with_api(&nnapi, nnapi_device, cache_dir, w, h);
        if (ctx) return ctx;
    }
    if (!g_err[0]) set_err("no MediaTek Neuron or NNAPI accelerator available");
    return NULL;
}

int npu_sr_mtk_exec(npu_sr_mtk *ctx, uint64_t in_bytes, uint64_t out_offset, uint64_t out_bytes, double *out_ms) {
    if (!ctx || !ctx->compilation || !ctx->memory) return 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    void *exec = NULL;
    int rc = ctx->api.execution_create(ctx->compilation, &exec);
    if (rc != MTK_NO_ERROR || !exec) {
        set_err("%s execution_create failed (%d)", ctx->api.name, rc);
        return 0;
    }
    rc = ctx->api.execution_set_input_from_memory(exec, 0, NULL, ctx->memory, 0, (size_t)in_bytes);
    if (rc == MTK_NO_ERROR)
        rc = ctx->api.execution_set_output_from_memory(exec, 0, NULL, ctx->memory, (size_t)out_offset, (size_t)out_bytes);
    if (rc == MTK_NO_ERROR) {
        if (ctx->burst && ctx->api.execution_burst_compute)
            rc = ctx->api.execution_burst_compute(exec, ctx->burst);
        else
            rc = ctx->api.execution_compute(exec);
    }
    ctx->api.execution_free(exec);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (out_ms) *out_ms = ms_between(&t0, &t1);
    if (rc != MTK_NO_ERROR) {
        set_err("%s execution failed (%d)", ctx->api.name, rc);
        return 0;
    }
    return 1;
}

void npu_sr_mtk_free(npu_sr_mtk *ctx) {
    if (!ctx) return;
    if (ctx->burst && ctx->api.burst_free) ctx->api.burst_free(ctx->burst);
    if (ctx->memory && ctx->api.memory_free) ctx->api.memory_free(ctx->memory);
    if (ctx->ahb) AHardwareBuffer_release(ctx->ahb);
    if (ctx->compilation && ctx->api.compilation_free) ctx->api.compilation_free(ctx->compilation);
    if (ctx->model && ctx->api.model_free) ctx->api.model_free(ctx->model);
    for (int i = 0; i < QSR_LAYERS; i++) free(ctx->weights[i]);
    free(ctx);
}
