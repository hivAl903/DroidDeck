"""Host C tests for the MediaTek APU 790 (Neuron Adapter + NNAPI) QuickSRNet backend."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
SOURCES = REPO / 'app/src/main/cpp/waylandcomp/src'


MOCK_COMMON = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t *dimensions;
    float scale;
    int32_t zeroPoint;
} OperandType;

typedef struct {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float *scales;
} SymmPerChannel;

struct MockOperand {
    int32_t type;
    uint32_t dim_count;
    uint32_t dims[4];
    float scale;
    int32_t zero_point;
    int has_value;
    size_t value_len;
    int32_t i32_val;
    int has_per_ch;
    uint32_t per_ch_dim;
    uint32_t per_ch_count;
};

struct MockOp {
    int32_t type;
    uint32_t in_count;
    uint32_t ins[12];
    uint32_t out_count;
    uint32_t outs[2];
};

struct MockModel {
    struct MockOperand ops[64];
    uint32_t op_count;
    struct MockOp nodes[16];
    uint32_t node_count;
    int io_set;
    uint32_t in_id;
    uint32_t out_id;
    int finished;
};

struct MockCompilation {
    struct MockModel *model;
    int pref;
    int prio;
    int cached;
    int finished;
};

struct MockMemory {
    const void *ahb;
};

struct MockExecution {
    struct MockCompilation *comp;
    const struct MockMemory *in_mem;
    size_t in_off, in_len;
    const struct MockMemory *out_mem;
    size_t out_off, out_len;
};

static int validate_model(const struct MockModel *m) {
    if (!m || !m->io_set || !m->finished) return 0;
    if (m->node_count != 5) return 0;
    /* 4 CONV_2D + 1 DEPTH_TO_SPACE */
    for (int i = 0; i < 4; i++) {
        const struct MockOp *n = &m->nodes[i];
        if (n->type != 3 || n->in_count != 10 || n->out_count != 1) return 0;
        const struct MockOperand *f = &m->ops[n->ins[1]];
        const struct MockOperand *b = &m->ops[n->ins[2]];
        if (f->type != 11 || f->dim_count != 4 || !f->has_per_ch || f->per_ch_dim != 0) return 0;
        if (f->per_ch_count != f->dims[0] || f->dims[1] != 3 || f->dims[2] != 3) return 0;
        if (!f->has_value || f->value_len != (size_t)f->dims[0] * 9u * f->dims[3]) return 0;
        if (b->type != 4 || b->dim_count != 1 || b->dims[0] != f->dims[0] || !b->has_value) return 0;
        /* Explicit padding=1, stride=1, activation=FUSED_NONE(0) */
        for (int k = 3; k <= 8; k++) {
            if (m->ops[n->ins[k]].type != 1 || m->ops[n->ins[k]].i32_val != 1) return 0;
        }
        if (m->ops[n->ins[9]].type != 1 || m->ops[n->ins[9]].i32_val != 0) return 0;
        const struct MockOperand *o = &m->ops[n->outs[0]];
        if (o->type != 5 || o->dim_count != 4 || o->zero_point != 0) return 0;
    }
    const struct MockOp *d2s = &m->nodes[4];
    if (d2s->type != 5 || d2s->in_count != 2 || d2s->out_count != 1) return 0;
    if (m->ops[d2s->ins[1]].type != 1 || m->ops[d2s->ins[1]].i32_val != 2) return 0;
    const struct MockOperand *in = &m->ops[m->in_id];
    const struct MockOperand *out = &m->ops[m->out_id];
    if (in->type != 5 || out->type != 5) return 0;
    if (out->dims[1] != in->dims[1] * 2u || out->dims[2] != in->dims[2] * 2u || out->dims[3] != 4u) return 0;
    return 1;
}

static int common_model_create(void **out) {
    *out = calloc(1, sizeof(struct MockModel));
    return *out ? 0 : 1;
}
static void common_model_free(void *m) { free(m); }
static int common_model_add_operand(void *vm, const OperandType *t) {
    struct MockModel *m = vm;
    if (!m || !t || m->op_count >= 64) return 4;
    struct MockOperand *o = &m->ops[m->op_count++];
    o->type = t->type;
    o->dim_count = t->dimensionCount;
    for (uint32_t i = 0; i < t->dimensionCount && i < 4; i++) o->dims[i] = t->dimensions[i];
    o->scale = t->scale;
    o->zero_point = t->zeroPoint;
    return 0;
}
static int common_model_set_value(void *vm, int32_t idx, const void *buf, size_t len) {
    struct MockModel *m = vm;
    if (!m || idx < 0 || (uint32_t)idx >= m->op_count || !buf || len == 0) return 4;
    struct MockOperand *o = &m->ops[idx];
    o->has_value = 1;
    o->value_len = len;
    if (o->type == 1 && len == sizeof(int32_t)) memcpy(&o->i32_val, buf, sizeof(int32_t));
    return 0;
}
static int common_model_set_per_ch(void *vm, int32_t idx, const SymmPerChannel *p) {
    struct MockModel *m = vm;
    if (!m || idx < 0 || (uint32_t)idx >= m->op_count || !p || !p->scales) return 4;
    struct MockOperand *o = &m->ops[idx];
    o->has_per_ch = 1;
    o->per_ch_dim = p->channelDim;
    o->per_ch_count = p->scaleCount;
    return 0;
}
static int common_model_add_op(void *vm, int32_t type, uint32_t in_c, const uint32_t *ins,
                               uint32_t out_c, const uint32_t *outs) {
    struct MockModel *m = vm;
    if (!m || m->node_count >= 16 || in_c > 12 || out_c > 2) return 4;
    struct MockOp *n = &m->nodes[m->node_count++];
    n->type = type;
    n->in_count = in_c;
    for (uint32_t i = 0; i < in_c; i++) n->ins[i] = ins[i];
    n->out_count = out_c;
    for (uint32_t i = 0; i < out_c; i++) n->outs[i] = outs[i];
    return 0;
}
static int common_model_io(void *vm, uint32_t in_c, const uint32_t *ins, uint32_t out_c, const uint32_t *outs) {
    struct MockModel *m = vm;
    if (!m || in_c != 1 || out_c != 1) return 4;
    m->io_set = 1;
    m->in_id = ins[0];
    m->out_id = outs[0];
    return 0;
}
static int common_model_finish(void *vm) {
    struct MockModel *m = vm;
    if (!m) return 4;
    m->finished = 1;
    return validate_model(m) ? 0 : 4;
}
static int common_mem_create(const void *ahb, void **out) {
    if (!ahb || !out) return 3;
    struct MockMemory *mem = calloc(1, sizeof *mem);
    if (!mem) return 1;
    mem->ahb = ahb;
    *out = mem;
    return 0;
}
static void common_mem_free(void *mem) { free(mem); }
static int common_exec_create(void *vc, void **out) {
    struct MockCompilation *c = vc;
    if (!c || !c->finished || !out) return 6;
    struct MockExecution *e = calloc(1, sizeof *e);
    if (!e) return 1;
    e->comp = c;
    *out = e;
    return 0;
}
static void common_exec_free(void *e) { free(e); }
static int common_exec_in(void *ve, int32_t idx, const OperandType *t, const void *mem, size_t off, size_t len) {
    (void)t;
    struct MockExecution *e = ve;
    if (!e || idx != 0 || !mem || off != 0 || len == 0) return 4;
    e->in_mem = mem;
    e->in_off = off;
    e->in_len = len;
    return 0;
}
static int common_exec_out(void *ve, int32_t idx, const OperandType *t, const void *mem, size_t off, size_t len) {
    (void)t;
    struct MockExecution *e = ve;
    if (!e || idx != 0 || !mem || off == 0 || len == 0) return 4;
    e->out_mem = mem;
    e->out_off = off;
    e->out_len = len;
    return 0;
}
static int common_exec_compute(void *ve) {
    struct MockExecution *e = ve;
    if (!e || !e->in_mem || !e->out_mem || e->in_mem != e->out_mem) return 6;
    if (e->out_off < e->in_len || e->out_len != e->in_len * 4u) return 4;
    return 0;
}
'''

MOCK_NEURON_C = MOCK_COMMON + r'''
typedef struct {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float *scales;
    uint32_t zeroPointCount;
    const int32_t *zeroPoints;
} PerChannel;

struct MockAhbHeader {
    uint64_t bytes;
    uint32_t format;
    uint64_t usage;
};

int NeuronModel_create(void **m) { return common_model_create(m); }
void NeuronModel_free(void *m) { common_model_free(m); }
int NeuronModel_addOperand(void *m, const OperandType *t) { return common_model_add_operand(m, t); }
int NeuronModel_setOperandValue(void *m, int32_t i, const void *b, size_t l) { return common_model_set_value(m, i, b, l); }
int NeuronModel_setOperandSymmPerChannelQuantParams(void *m, int32_t i, const SymmPerChannel *p) {
    const char *fail = getenv("MOCK_NEURON_FAIL_SYMM_PC");
    if (fail && strcmp(fail, "1") == 0) return 4;
    return common_model_set_per_ch(m, i, p);
}
int NeuronModel_setOperandPerChannelQuantParams(void *m, int32_t i, const PerChannel *p) {
    if (!p || p->zeroPointCount != p->scaleCount || !p->zeroPoints) return 4;
    for (uint32_t k = 0; k < p->zeroPointCount; k++) {
        if (p->zeroPoints[k] != 0) return 4;
    }
    const SymmPerChannel sp = {.channelDim = p->channelDim, .scaleCount = p->scaleCount, .scales = p->scales};
    return common_model_set_per_ch(m, i, &sp);
}
int NeuronModel_addOperation(void *m, int32_t t, uint32_t ic, const uint32_t *in, uint32_t oc, const uint32_t *out) { return common_model_add_op(m, t, ic, in, oc, out); }
int NeuronModel_identifyInputsAndOutputs(void *m, uint32_t ic, const uint32_t *in, uint32_t oc, const uint32_t *out) { return common_model_io(m, ic, in, oc, out); }
int NeuronModel_finish(void *m) { return common_model_finish(m); }
int NeuronCompilation_create(void *m, void **out) {
    struct MockCompilation *c = calloc(1, sizeof *c);
    if (!c) return 1;
    c->model = m;
    *out = c;
    return 0;
}
void NeuronCompilation_free(void *c) { free(c); }
int NeuronCompilation_setPreference(void *vc, int32_t p) { ((struct MockCompilation *)vc)->pref = p; return 0; }
int NeuronCompilation_setPriority(void *vc, int32_t p) { ((struct MockCompilation *)vc)->prio = p; return 0; }
int NeuronCompilation_finish(void *vc) {
    const char *fail = getenv("MOCK_NEURON_FAIL_COMPILE");
    if (fail && strcmp(fail, "1") == 0) return 5;
    struct MockCompilation *c = vc;
    if (!validate_model(c->model)) return 4;
    c->finished = 1;
    return 0;
}
int NeuronMemory_createFromAHardwareBuffer(const void *ahb, void **out) {
    const char *reject = getenv("MOCK_NEURON_REJECT_GPU_AHB");
    if (reject && strcmp(reject, "1") == 0 && ahb) {
        const struct MockAhbHeader *h = ahb;
        if (h->usage & (1ULL << 24)) return 4;
    }
    return common_mem_create(ahb, out);
}
void NeuronMemory_free(void *m) { common_mem_free(m); }
int NeuronExecution_create(void *c, void **out) { return common_exec_create(c, out); }
void NeuronExecution_free(void *e) { common_exec_free(e); }
int NeuronExecution_setInputFromMemory(void *e, int32_t i, const OperandType *t, const void *m, size_t o, size_t l) { return common_exec_in(e, i, t, m, o, l); }
int NeuronExecution_setOutputFromMemory(void *e, int32_t i, const OperandType *t, const void *m, size_t o, size_t l) { return common_exec_out(e, i, t, m, o, l); }
int NeuronExecution_compute(void *e) { return common_exec_compute(e); }
'''

MOCK_NNAPI_C = MOCK_COMMON + r'''
struct MockDevice { const char *name; int32_t type; };
static struct MockDevice g_devs[3] = {
    {"nnapi-reference", 2},
    {"qti-htp", 4},
    {"mtk-neuron", 4},
};

int ANeuralNetworks_getDeviceCount(uint32_t *n) {
    const char *mtk = getenv("MOCK_NNAPI_HAS_MTK");
    *n = (mtk && strcmp(mtk, "1") == 0) ? 3u : 2u;
    return 0;
}
int ANeuralNetworks_getDevice(uint32_t idx, void **dev) {
    uint32_t n = 0;
    ANeuralNetworks_getDeviceCount(&n);
    if (idx >= n) return 4;
    *dev = &g_devs[idx];
    return 0;
}
int ANeuralNetworksDevice_getName(const void *d, const char **name) { *name = ((const struct MockDevice *)d)->name; return 0; }
int ANeuralNetworksDevice_getType(const void *d, int32_t *type) { *type = ((const struct MockDevice *)d)->type; return 0; }

int ANeuralNetworksModel_create(void **m) { return common_model_create(m); }
void ANeuralNetworksModel_free(void *m) { common_model_free(m); }
int ANeuralNetworksModel_addOperand(void *m, const OperandType *t) { return common_model_add_operand(m, t); }
int ANeuralNetworksModel_setOperandValue(void *m, int32_t i, const void *b, size_t l) { return common_model_set_value(m, i, b, l); }
int ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(void *m, int32_t i, const SymmPerChannel *p) { return common_model_set_per_ch(m, i, p); }
int ANeuralNetworksModel_addOperation(void *m, int32_t t, uint32_t ic, const uint32_t *in, uint32_t oc, const uint32_t *out) { return common_model_add_op(m, t, ic, in, oc, out); }
int ANeuralNetworksModel_identifyInputsAndOutputs(void *m, uint32_t ic, const uint32_t *in, uint32_t oc, const uint32_t *out) { return common_model_io(m, ic, in, oc, out); }
int ANeuralNetworksModel_finish(void *m) { return common_model_finish(m); }

int ANeuralNetworksCompilation_createForDevices(void *m, const void *const *devs, uint32_t n, void **out) {
    if (n != 1 || devs[0] != &g_devs[2]) return 4;
    struct MockCompilation *c = calloc(1, sizeof *c);
    if (!c) return 1;
    c->model = m;
    *out = c;
    return 0;
}
void ANeuralNetworksCompilation_free(void *c) { free(c); }
int ANeuralNetworksCompilation_setPreference(void *vc, int32_t p) { ((struct MockCompilation *)vc)->pref = p; return 0; }
int ANeuralNetworksCompilation_setPriority(void *vc, int32_t p) { ((struct MockCompilation *)vc)->prio = p; return 0; }
int ANeuralNetworksCompilation_setCaching(void *vc, const char *dir, const uint8_t *tok) {
    if (!dir || !tok) return 3;
    ((struct MockCompilation *)vc)->cached = 1;
    return 0;
}
int ANeuralNetworksCompilation_finish(void *vc) {
    struct MockCompilation *c = vc;
    if (!validate_model(c->model) || !c->cached) return 4;
    c->finished = 1;
    return 0;
}
int ANeuralNetworksMemory_createFromAHardwareBuffer(const void *ahb, void **out) { return common_mem_create(ahb, out); }
void ANeuralNetworksMemory_free(void *m) { common_mem_free(m); }
int ANeuralNetworksExecution_create(void *c, void **out) { return common_exec_create(c, out); }
void ANeuralNetworksExecution_free(void *e) { common_exec_free(e); }
int ANeuralNetworksExecution_setInputFromMemory(void *e, int32_t i, const OperandType *t, const void *m, size_t o, size_t l) { return common_exec_in(e, i, t, m, o, l); }
int ANeuralNetworksExecution_setOutputFromMemory(void *e, int32_t i, const OperandType *t, const void *m, size_t o, size_t l) { return common_exec_out(e, i, t, m, o, l); }
int ANeuralNetworksExecution_compute(void *e) { return common_exec_compute(e); }
int ANeuralNetworksBurst_create(void *c, void **out) {
    if (!c || !out) return 3;
    *out = calloc(1, 8);
    return *out ? 0 : 1;
}
void ANeuralNetworksBurst_free(void *b) { free(b); }
int ANeuralNetworksExecution_burstCompute(void *e, void *b) {
    if (!b) return 3;
    return common_exec_compute(e);
}
'''


class NpuSrMtkTest(unittest.TestCase):
    def test_mediatek_apu_graph_fallback_and_device_filtering(self):
        compiler = shutil.which(os.environ.get('CC', 'cc'))
        if compiler is None:
            self.skipTest('A host C compiler is required')
        with tempfile.TemporaryDirectory(prefix='droiddeck-npu-sr-mtk-') as tmp:
            folder = Path(tmp)
            neuron_src = folder / 'mock_neuron.c'
            nnapi_src = folder / 'mock_nnapi.c'
            neuron_so = folder / 'mock_neuron.so'
            nnapi_so = folder / 'mock_nnapi.so'
            binary = folder / 'npu-sr-mtk-test'

            neuron_src.write_text(MOCK_NEURON_C)
            nnapi_src.write_text(MOCK_NNAPI_C)

            for src, dst in ((neuron_src, neuron_so), (nnapi_src, nnapi_so)):
                r = subprocess.run(
                    [compiler, '-std=c11', '-shared', '-fPIC', '-Wall', '-Wextra', str(src), '-o', str(dst)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, r.stderr)

            build = subprocess.run(
                [
                    compiler, '-std=c11', '-pthread', '-Wall', '-Wextra', '-Werror',
                    '-Wno-unused-parameter', '-Wno-missing-field-initializers',
                    '-DNPU_SR_MTK_TESTING',
                    f'-I{SOURCES}',
                    str(SOURCES / 'npu_sr_mtk.c'),
                    str(REPO / 'tools/tests/npu_sr_mtk_harness.c'),
                    '-ldl', '-o', str(binary),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(build.returncode, 0, build.stderr)

            run = subprocess.run([str(binary), str(neuron_so), str(nnapi_so)], capture_output=True, text=True, timeout=30)
            self.assertEqual((run.returncode, run.stdout.strip()), (0, 'PASS'), run.stderr)


if __name__ == '__main__':
    unittest.main()
