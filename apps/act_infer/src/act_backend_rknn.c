/* act_backend_rknn.c —— RKNN 后端（任务二：RK3588 NPU） */

#include "act_backend.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rknn_api.h"

#define STATE_DIM 2
#define ACTION_ELEMS (1 * 8 * 3)
#define IMAGE_ELEMS (1 * 3 * 224 * 224)
#define STATE_ELEMS (1 * STATE_DIM)
#define EXPECTED_INPUTS 2
#define EXPECTED_OUTPUTS 1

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

static void format_dims(const rknn_tensor_attr *attr, char *buf, size_t cap)
{
    if (!cap) return;
    size_t pos = 0;
    buf[pos++] = '[';
    for (uint32_t d = 0; d < attr->n_dims; ++d) {
        int n = snprintf(buf + pos, cap - pos, "%s%u", d ? "," : "",
                         attr->dims[d]);
        if (n < 0) break;
        if ((size_t)n >= cap - pos) {
            pos = cap - 1;
            break;
        }
        pos += (size_t)n;
    }
    if (pos + 2 <= cap) {
        buf[pos++] = ']';
        buf[pos] = '\0';
    } else {
        buf[cap - 1] = '\0';
    }
}

static int dtype_supported(rknn_tensor_type type)
{
    /* RKNN_QUERY_*_ATTR 报告模型原生 dtype：仓库 fp16 模型为 FLOAT16；
     * 运行时以 RKNN_TENSOR_FLOAT32 输入、want_float=1 取输出。 */
    return type == RKNN_TENSOR_FLOAT32 || type == RKNN_TENSOR_FLOAT16;
}

static int dims_equal(const rknn_tensor_attr *attr, const uint32_t *want,
                      uint32_t n)
{
    if (attr->n_dims != n) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (attr->dims[i] != want[i]) return 0;
    }
    return 1;
}

static int format_allowed(rknn_tensor_format fmt)
{
    return fmt == RKNN_TENSOR_NCHW || fmt == RKNN_TENSOR_NHWC ||
           fmt == RKNN_TENSOR_UNDEFINED;
}

/*
 * 实测属性基准（apps/act_infer/models/act_fp16.rknn，RKNN API 2.5.0 / driver 0.9.8）：
 *   in[0]  name=image n_dims=4 dims=[1,224,224,3] fmt=NHWC      type=FLOAT16 n_elems=150528
 *   in[1]  name=state n_dims=2 dims=[1,2]         fmt=UNDEFINED type=FLOAT16 n_elems=2
 *   out[0] name=action n_dims=3 dims=[1,8,3]      fmt=UNDEFINED type=FLOAT16 n_elems=24
 *
 * 兼容规则：image 接受图像布局 NHWC [1,224,224,3] 或 NCHW [1,3,224,224]，
 * 但 dims 必须与 fmt 一致；state 要求 [1,2]；输出严格要求 3 维 [1,8,3]。
 * dtype 只接受 FLOAT32/FLOAT16，拒绝把量化整型或错误维度当作合法模型。
 */
static int check_input_attr(const rknn_tensor_attr *attr, uint32_t index)
{
    char got_dims[128];
    format_dims(attr, got_dims, sizeof(got_dims));

    const char *want_name = index == 0 ? "image" : "state";
    if (strncmp(attr->name, want_name, RKNN_MAX_NAME_LEN) != 0) {
        fprintf(stderr,
                "[rknn] input[%u] name mismatch: expected \"%s\", got \"%.*s\"\n",
                index, want_name, RKNN_MAX_NAME_LEN, attr->name);
        return -1;
    }
    if (!dtype_supported(attr->type)) {
        fprintf(stderr,
                "[rknn] input[%u] (%s) dtype mismatch: expected FLOAT32 or "
                "FLOAT16, got %s (%d)\n",
                index, want_name, get_type_string(attr->type), (int)attr->type);
        return -1;
    }

    if (index == 0) {
        static const uint32_t want_nhwc[4] = {1, 224, 224, 3};
        static const uint32_t want_nchw[4] = {1, 3, 224, 224};
        const int is_nhwc = dims_equal(attr, want_nhwc, 4) &&
                            (attr->fmt == RKNN_TENSOR_NHWC ||
                             attr->fmt == RKNN_TENSOR_UNDEFINED);
        const int is_nchw = dims_equal(attr, want_nchw, 4) &&
                            (attr->fmt == RKNN_TENSOR_NCHW ||
                             attr->fmt == RKNN_TENSOR_UNDEFINED);
        if (!is_nhwc && !is_nchw) {
            fprintf(stderr,
                    "[rknn] input[0] (image) shape/layout mismatch: expected "
                    "[1,224,224,3] (NHWC) or [1,3,224,224] (NCHW), got n_dims=%u "
                    "dims=%s fmt=%s (%d)\n",
                    attr->n_dims, got_dims, get_format_string(attr->fmt),
                    (int)attr->fmt);
            return -1;
        }
        if (attr->n_elems != IMAGE_ELEMS) {
            fprintf(stderr,
                    "[rknn] input[0] (image) element count mismatch: expected "
                    "%d, got %u\n",
                    IMAGE_ELEMS, attr->n_elems);
            return -1;
        }
    } else {
        static const uint32_t want_state[2] = {1, STATE_DIM};
        if (!dims_equal(attr, want_state, 2) || !format_allowed(attr->fmt)) {
            fprintf(stderr,
                    "[rknn] input[1] (state) shape/layout mismatch: expected "
                    "[1,2], got n_dims=%u dims=%s fmt=%s (%d)\n",
                    attr->n_dims, got_dims, get_format_string(attr->fmt),
                    (int)attr->fmt);
            return -1;
        }
        if (attr->n_elems != STATE_ELEMS) {
            fprintf(stderr,
                    "[rknn] input[1] (state) element count mismatch: expected "
                    "%d, got %u\n",
                    STATE_ELEMS, attr->n_elems);
            return -1;
        }
    }
    return 0;
}

static int check_output_attr(const rknn_tensor_attr *attr)
{
    static const uint32_t want_dims[3] = {1, 8, 3};
    char got_dims[128];
    format_dims(attr, got_dims, sizeof(got_dims));

    if (strncmp(attr->name, "action", RKNN_MAX_NAME_LEN) != 0) {
        fprintf(stderr,
                "[rknn] output[0] name mismatch: expected \"action\", got \"%.*s\"\n",
                RKNN_MAX_NAME_LEN, attr->name);
        return -1;
    }
    if (!dims_equal(attr, want_dims, 3) || !format_allowed(attr->fmt)) {
        fprintf(stderr,
                "[rknn] output[0] shape/layout mismatch: expected "
                "[1,8,3], got n_dims=%u dims=%s fmt=%s (%d)\n",
                attr->n_dims, got_dims, get_format_string(attr->fmt),
                (int)attr->fmt);
        return -1;
    }
    if (!dtype_supported(attr->type)) {
        fprintf(stderr,
                "[rknn] output[0] dtype mismatch: expected FLOAT32 or FLOAT16, "
                "got %s (%d)\n",
                get_type_string(attr->type), (int)attr->type);
        return -1;
    }
    if (attr->n_elems != ACTION_ELEMS) {
        fprintf(stderr,
                "[rknn] output[0] element count mismatch: expected %d, got %u\n",
                ACTION_ELEMS, attr->n_elems);
        return -1;
    }
    return 0;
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
    if (fseek(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "[rknn] fseek(%s) failed\n", model_path);
        fclose(f);
        return -1;
    }
    long n = ftell(f);
    if (n < 0) {
        fprintf(stderr, "[rknn] ftell(%s) failed\n", model_path);
        fclose(f);
        return -1;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "[rknn] rewind(%s) failed\n", model_path);
        fclose(f);
        return -1;
    }
    if (n == 0) {
        fclose(f);
        fprintf(stderr, "[rknn] empty model: %s\n", model_path);
        return -1;
    }
    if ((unsigned long)n > (unsigned long)UINT32_MAX) {
        fprintf(stderr, "[rknn] model too large for RKNN API: %ld bytes (max %u)\n",
                n, UINT32_MAX);
        fclose(f);
        return -1;
    }
    void *model = malloc((size_t)n);
    if (!model) {
        fprintf(stderr, "[rknn] malloc(%ld) failed\n", n);
        fclose(f);
        return -1;
    }
    size_t got = fread(model, 1, (size_t)n, f);
    if (got != (size_t)n) {
        fclose(f);
        free(model);
        fprintf(stderr, "[rknn] short read: got %zu of %ld bytes\n", got, n);
        return -1;
    }
    fclose(f);

    /* 不开 perf 采集以避免额外开销；core_mask 由 --core 指定 */
    uint32_t flags = RKNN_FLAG_PRIOR_HIGH;
    int ret = rknn_init(&p->ctx, model, (uint32_t)n, flags, NULL);
    free(model);
    if (ret != RKNN_SUCC) {
        fprintf(stderr, "[rknn] rknn_init(model, %ld bytes) -> %s (%d)\n", n,
                rknn_err(ret), ret);
        return -1;
    }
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
    memset(&io_num, 0, sizeof(io_num));
    RKNN_TRY(self, rknn_query(p->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num,
                              sizeof(io_num)));
    fprintf(stderr, "[rknn] inputs=%u outputs=%u\n", io_num.n_input,
            io_num.n_output);
    if (io_num.n_input != EXPECTED_INPUTS || io_num.n_output != EXPECTED_OUTPUTS) {
        fprintf(stderr,
                "[rknn] unexpected io count: expected %d inputs / %d output, "
                "got %u / %u\n",
                EXPECTED_INPUTS, EXPECTED_OUTPUTS, io_num.n_input,
                io_num.n_output);
        return -1;
    }

    rknn_sdk_version ver;
    if (rknn_query(p->ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)) ==
        RKNN_SUCC) {
        fprintf(stderr, "[rknn] api=%s driver=%s\n", ver.api_version,
                ver.drv_version);
    }

    /* 模型输入输出属性：必需查询失败必须终止初始化 */
    for (uint32_t i = 0; i < EXPECTED_INPUTS; ++i) {
        rknn_tensor_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.index = i;
        int qret = rknn_query(p->ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr));
        if (qret != RKNN_SUCC) {
            fprintf(stderr,
                    "[rknn] RKNN_QUERY_INPUT_ATTR[%u] -> %s (%d)\n", i,
                    rknn_err(qret), qret);
            return -1;
        }
        char dims[128];
        format_dims(&attr, dims, sizeof(dims));
        fprintf(stderr,
                "[rknn] in[%u] %s n_dims=%u dims=%s fmt=%s type=%s n_elems=%u\n",
                i, attr.name, attr.n_dims, dims, get_format_string(attr.fmt),
                get_type_string(attr.type), attr.n_elems);
        if (check_input_attr(&attr, i) != 0) {
            return -1;
        }
    }

    rknn_tensor_attr out_attr;
    memset(&out_attr, 0, sizeof(out_attr));
    out_attr.index = 0;
    int qret = rknn_query(p->ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr,
                          sizeof(out_attr));
    if (qret != RKNN_SUCC) {
        fprintf(stderr, "[rknn] RKNN_QUERY_OUTPUT_ATTR[0] -> %s (%d)\n",
                rknn_err(qret), qret);
        return -1;
    }
    {
        char dims[128];
        format_dims(&out_attr, dims, sizeof(dims));
        fprintf(stderr,
                "[rknn] out[0] %s n_dims=%u dims=%s fmt=%s type=%s n_elems=%u\n",
                out_attr.name, out_attr.n_dims, dims,
                get_format_string(out_attr.fmt), get_type_string(out_attr.type),
                out_attr.n_elems);
    }
    if (check_output_attr(&out_attr) != 0) {
        return -1;
    }
    return 0;
}

static int rknn_run_backend(ActBackend *self, const float *image,
                            const float *state, float *action_out)
{
    RknnPriv *p = self->priv;

    /* 输入顺序与导出时的 input_names 一致：image, state。
     * 运行时以 NCHW 传入（act_main 的 CHW 缓冲），librknnrt 内部转换为模型
     * 原生的 NHWC 布局；type 固定 FLOAT32，由驱动再量化到模型 fp16。 */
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
