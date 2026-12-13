/* act_backend_ort.c —— ONNX Runtime C API 后端（任务三：QEMU / CPU） */

#include "act_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime_c_api.h"

#define IMAGE_ELEMS (1 * 1 * 3 * 224 * 224)
#define STATE_DIM 2
#define ACTION_ELEMS (1 * 8 * 3)

typedef struct {
    const OrtApi *ort;
    OrtEnv *env;
    OrtSession *session;
    OrtSessionOptions *opts;
    OrtMemoryInfo *mem;
    OrtAllocator *alloc;   /* ORT 默认分配器，用于释放 name 字符串 */
    char *input_image_name;
    char *input_state_name;
    char *output_name;
} OrtPriv;

#define CHECK_ORT(self, expr)                                                   \
    do {                                                                        \
        OrtStatus *_s = (expr);                                                 \
        if (_s) {                                                               \
            fprintf(stderr, "[ort] %s\n",                                       \
                    ((OrtPriv *)(self)->priv)->ort->GetErrorMessage(_s));       \
            return -1;                                                          \
        }                                                                       \
    } while (0)

static int ort_init(ActBackend *self, const char *model_path, int core_mask)
{
    (void)core_mask;
    OrtPriv *p = self->priv;
    p->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!p->ort) {
        fprintf(stderr, "[ort] GetApi failed\n");
        return -1;
    }
    CHECK_ORT(self, p->ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "act", &p->env));
    CHECK_ORT(self, p->ort->CreateSessionOptions(&p->opts));
    CHECK_ORT(self, p->ort->SetIntraOpNumThreads(p->opts, 4));
    CHECK_ORT(self, p->ort->SetSessionGraphOptimizationLevel(
                        p->opts, ORT_ENABLE_ALL));
    CHECK_ORT(self, p->ort->CreateSession(p->env, model_path, p->opts,
                                         &p->session));
    CHECK_ORT(self, p->ort->CreateCpuMemoryInfo(OrtArenaAllocator,
                                                OrtMemTypeDefault, &p->mem));

    size_t n_in = 0, n_out = 0;
    CHECK_ORT(self, p->ort->SessionGetInputCount(p->session, &n_in));
    CHECK_ORT(self, p->ort->SessionGetOutputCount(p->session, &n_out));
    if (n_in != 2 || n_out != 1) {
        fprintf(stderr, "[ort] unexpected io count in=%zu out=%zu (expect 2/1)\n",
                n_in, n_out);
        return -1;
    }
    const char *names[2] = {"image", "state"};
    CHECK_ORT(self, p->ort->GetAllocatorWithDefaultOptions(&p->alloc));
    for (size_t i = 0; i < 2; ++i) {
        char *got = NULL;
        CHECK_ORT(self, p->ort->SessionGetInputName(p->session, i, p->alloc,
                                                   &got));
        if (strcmp(got, names[0]) == 0) {
            p->input_image_name = got;
        } else if (strcmp(got, names[1]) == 0) {
            p->input_state_name = got;
        } else {
            fprintf(stderr, "[ort] unknown input %s\n", got);
            p->alloc->Free(p->alloc, got);
            return -1;
        }
    }
    if (!p->input_image_name || !p->input_state_name) {
        fprintf(stderr, "[ort] model must have both 'image' and 'state' inputs\n");
        return -1;
    }
    CHECK_ORT(self, p->ort->SessionGetOutputName(p->session, 0, p->alloc,
                                                &p->output_name));
    return 0;
}

static int ort_run(ActBackend *self, const float *image, const float *state,
                   float *action_out)
{
    OrtPriv *p = self->priv;
    int64_t img_shape[5] = {1, 1, 3, 224, 224};
    int64_t st_shape[2] = {1, STATE_DIM};
    int64_t out_shape[3] = {1, 8, 3};

    OrtValue *in_img = NULL, *in_st = NULL, *out = NULL;
    CHECK_ORT(self, p->ort->CreateTensorWithDataAsOrtValue(
                        p->mem, (void *)image, IMAGE_ELEMS * sizeof(float),
                        img_shape, 5, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        &in_img));
    CHECK_ORT(self, p->ort->CreateTensorWithDataAsOrtValue(
                        p->mem, (void *)state, STATE_DIM * sizeof(float),
                        st_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        &in_st));

    const char *in_names[2] = {p->input_image_name, p->input_state_name};
    const OrtValue *in_vals[2] = {in_img, in_st};
    const char *out_names[1] = {p->output_name};

    OrtStatus *st = p->ort->Run(p->session, NULL, in_names, in_vals, 2,
                                out_names, 1, &out);
    p->ort->ReleaseValue(in_img);
    p->ort->ReleaseValue(in_st);
    if (st) {
        fprintf(stderr, "[ort] run: %s\n", p->ort->GetErrorMessage(st));
        p->ort->ReleaseStatus(st);
        return -1;
    }

    /* 零拷贝读输出 */
    void *raw = NULL;
    CHECK_ORT(self, p->ort->GetTensorMutableData(out, &raw));
    OrtTensorTypeAndShapeInfo *info = NULL;
    CHECK_ORT(self, p->ort->GetTensorTypeAndShape(out, &info));
    size_t count = 0;
    CHECK_ORT(self, p->ort->GetTensorShapeElementCount(info, &count));
    if (count != ACTION_ELEMS) {
        fprintf(stderr, "[ort] output count %zu != %d\n", count, ACTION_ELEMS);
        p->ort->ReleaseTensorTypeAndShapeInfo(info);
        p->ort->ReleaseValue(out);
        return -1;
    }
    memcpy(action_out, raw, ACTION_ELEMS * sizeof(float));
    p->ort->ReleaseTensorTypeAndShapeInfo(info);
    p->ort->ReleaseValue(out);
    (void)out_shape;
    return 0;
}

static void ort_reset(ActBackend *self) { (void)self; }

static void ort_destroy(ActBackend *self)
{
    OrtPriv *p = self->priv;
    if (!p) return;
    if (p->session) p->ort->ReleaseSession(p->session);
    if (p->opts) p->ort->ReleaseSessionOptions(p->opts);
    if (p->mem) p->ort->ReleaseMemoryInfo(p->mem);
    if (p->env) p->ort->ReleaseEnv(p->env);
    if (p->alloc) {
        if (p->input_image_name) p->alloc->Free(p->alloc, p->input_image_name);
        if (p->input_state_name) p->alloc->Free(p->alloc, p->input_state_name);
        if (p->output_name) p->alloc->Free(p->alloc, p->output_name);
    } else {
        free(p->input_image_name);
        free(p->input_state_name);
        free(p->output_name);
    }
    free(p);
    free(self);
}

ActBackend *act_backend_ort_create(void)
{
    ActBackend *b = calloc(1, sizeof(*b));
    OrtPriv *p = calloc(1, sizeof(*p));
    if (!b || !p) {
        free(b);
        free(p);
        return NULL;
    }
    b->name = "ort-cpu";
    b->priv = p;
    b->init = ort_init;
    b->run = ort_run;
    b->reset = ort_reset;
    b->destroy = ort_destroy;
    return b;
}
