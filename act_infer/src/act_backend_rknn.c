/* act_backend_rknn.c —— RKNN 后端（任务二：RK3588 NPU） */

#include "act_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rknn_api.h"

#define STATE_DIM 2
#define ACTION_ELEMS (1 * 8 * 3)
#define IMAGE_ELEMS (1 * 3 * 224 * 224)

typedef struct {
    rknn_context ctx;
    int inited;
} RknnPriv;

static const char *rknn_err(int ret)
{
    switch (ret) {
        case RKNN_SUCC: return "RKNN_SUCC";
        case RKNN_ERR_FAIL: return "RKNN_ERR_FAIL";
        case RKNN_ERR_TIMEOUT: return "RKNN_ERR_TIMEOUT";
        case RKNN_ERR_DEVICE_UNAVAILABLE: return "RKNN_ERR_DEVICE_UNAVAILABLE";
        case RKNN_ERR_MALLOC_FAIL: return "RKNN_ERR_MALLOC_FAIL";
        case RKNN_ERR_PARAM_INVALID: return "RKNN_ERR_PARAM_INVALID";
        case RKNN_ERR_MODEL_INVALID: return "RKNN_ERR_MODEL_INVALID";
        case RKNN_ERR_CTX_INVALID: return "RKNN_ERR_CTX_INVALID";
        case RKNN_ERR_INPUT_INVALID: return "RKNN_ERR_INPUT_INVALID";
        case RKNN_ERR_OUTPUT_INVALID: return "RKNN_ERR_OUTPUT_INVALID";
        default: return "RKNN_ERR_UNKNOWN";
    }
}

#define RKNN_TRY(self, expr)                                                    \
    do {                                                                        \
        int _r = (expr);                                                        \
        if (_r != RKNN_SUCC) {                                                  \
            fprintf(stderr, "[rknn] %s -> %s (%d)\n", #expr, rknn_err(_r), _r); \
            return -1;                                                          \
        }                                                                       \
    } while (0)

static uint64_t attr_elems(const rknn_tensor_attr *attr)
{
    uint64_t n = 1;
    for (uint32_t d = 0; d < attr->n_dims && d < RKNN_MAX_DIMS; ++d) {
        n *= attr->dims[d];
    }
    return n;
}

static int rknn_init_backend(ActBackend *self, const char *model_path,
                             int core_mask)
{
    RknnPriv *p = self->priv;
    FILE *f = fopen(model_path, "rb");
    if (!f) {
        perror(model_path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    if (n <= 0) {
        fclose(f);
        fprintf(stderr, "[rknn] empty model\n");
        return -1;
    }
    void *model = malloc((size_t)n);
    if (!model || fread(model, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(model);
        fprintf(stderr, "[rknn] short read\n");
        return -1;
    }
    fclose(f);

    /* 不开 perf 采集以避免额外开销；core_mask 由 --core 指定 */
    uint32_t flags = RKNN_FLAG_PRIOR_HIGH;
    RKNN_TRY(self, rknn_init(&p->ctx, model, (uint32_t)n, flags, NULL));
    free(model);
    p->inited = 1;

    if (core_mask > 0) {
        rknn_core_mask mask = RKNN_NPU_CORE_AUTO;
        switch (core_mask) {
            case 1: mask = RKNN_NPU_CORE_0; break;
            case 2: mask = RKNN_NPU_CORE_0_1; break;
            case 3: mask = RKNN_NPU_CORE_0_1_2; break;
            default: mask = RKNN_NPU_CORE_AUTO; break;
        }
        RKNN_TRY(self, rknn_set_core_mask(p->ctx, mask));
    }

    rknn_input_output_num io_num;
    RKNN_TRY(self, rknn_query(p->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num,
                              sizeof(io_num)));
    fprintf(stderr, "[rknn] inputs=%u outputs=%u\n", io_num.n_input,
            io_num.n_output);
    if (io_num.n_input != 2 || io_num.n_output != 1) {
        fprintf(stderr, "[rknn] unexpected io count (expect 2 inputs, 1 output)\n");
        return -1;
    }

    rknn_sdk_version ver;
    if (rknn_query(p->ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)) ==
        RKNN_SUCC) {
        fprintf(stderr, "[rknn] api=%s driver=%s\n", ver.api_version,
                ver.drv_version);
    }

    /* 模型输入输出属性：确认形状与 dtype，避免顺序错配 */
    const uint64_t want_in[2] = {IMAGE_ELEMS, STATE_DIM};
    for (uint32_t i = 0; i < io_num.n_input; ++i) {
        rknn_tensor_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.index = i;
        if (rknn_query(p->ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) ==
            RKNN_SUCC) {
            fprintf(stderr, "[rknn] in[%u] %s dims=%u,%u,%u,%u fmt=%d type=%d\n",
                    i, attr.name, attr.dims[0], attr.dims[1], attr.dims[2],
                    attr.dims[3], attr.fmt, attr.type);
            if (attr_elems(&attr) != want_in[i]) {
                fprintf(stderr, "[rknn] input %u has %llu elems, expected %llu "
                        "(input order must be image, state)\n",
                        i, (unsigned long long)attr_elems(&attr),
                        (unsigned long long)want_in[i]);
                return -1;
            }
        }
    }
    rknn_tensor_attr out_attr;
    memset(&out_attr, 0, sizeof(out_attr));
    out_attr.index = 0;
    if (rknn_query(p->ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr,
                   sizeof(out_attr)) == RKNN_SUCC &&
        attr_elems(&out_attr) != ACTION_ELEMS) {
        fprintf(stderr, "[rknn] output has %llu elems, expected %d\n",
                (unsigned long long)attr_elems(&out_attr), ACTION_ELEMS);
        return -1;
    }
    return 0;
}

static int rknn_run_backend(ActBackend *self, const float *image,
                            const float *state, float *action_out)
{
    RknnPriv *p = self->priv;

    /* 输入顺序与导出时的 input_names 一致：image, state */
    rknn_input inputs[2];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].size = IMAGE_ELEMS * sizeof(float);
    inputs[0].fmt = RKNN_TENSOR_NCHW;
    inputs[0].buf = (void *)image;
    inputs[1].index = 1;
    inputs[1].type = RKNN_TENSOR_FLOAT32;
    inputs[1].size = STATE_DIM * sizeof(float);
    inputs[1].fmt = RKNN_TENSOR_NCHW;
    inputs[1].buf = (void *)state;

    RKNN_TRY(self, rknn_inputs_set(p->ctx, 2, inputs));
    RKNN_TRY(self, rknn_run(p->ctx, NULL));

    rknn_output outputs[1];
    memset(outputs, 0, sizeof(outputs));
    outputs[0].index = 0;
    outputs[0].want_float = 1;
    outputs[0].is_prealloc = 0;
    RKNN_TRY(self, rknn_outputs_get(p->ctx, 1, outputs, NULL));

    if (outputs[0].size < ACTION_ELEMS * sizeof(float)) {
        fprintf(stderr, "[rknn] output too small: %u\n", outputs[0].size);
        rknn_outputs_release(p->ctx, 1, outputs);
        return -1;
    }
    memcpy(action_out, outputs[0].buf, ACTION_ELEMS * sizeof(float));
    rknn_outputs_release(p->ctx, 1, outputs);
    return 0;
}

static void rknn_reset_backend(ActBackend *self) { (void)self; }

static void rknn_destroy_backend(ActBackend *self)
{
    RknnPriv *p = self->priv;
    if (p) {
        if (p->inited) rknn_destroy(p->ctx);
        free(p);
    }
    free(self);
}

ActBackend *act_backend_rknn_create(void)
{
    ActBackend *b = calloc(1, sizeof(*b));
    RknnPriv *p = calloc(1, sizeof(*p));
    if (!b || !p) {
        free(b);
        free(p);
        return NULL;
    }
    b->name = "rknn-npu";
    b->priv = p;
    b->init = rknn_init_backend;
    b->run = rknn_run_backend;
    b->reset = rknn_reset_backend;
    b->destroy = rknn_destroy_backend;
    return b;
}
