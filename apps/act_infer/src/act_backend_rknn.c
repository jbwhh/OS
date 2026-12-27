/* act_backend_rknn.c —— RKNN 后端（任务二：RK3588 NPU）
 *
 * SPDX-License-Identifier: Apache-2.0
 * 本封装代码为本项目编写，以 Apache-2.0 授权。
 * 第三方依赖声明：链接 Rockchip RKNN Runtime（librknnrt.so）并使用官方 rknn_api.h；
 * 相关头文件与运行库版权归 Rockchip 所有，遵循 Rockchip SDK 分发条款，
 * 不纳入本文件的 Apache-2.0 授权范围。
 */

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
    int zero_copy_inputs;
    rknn_tensor_mem *in_mem[2];
} RknnPriv;

#if defined(__FLT16_MANT_DIG__)
#define ACT_RKNN_HAVE_FLOAT16 1
#else
#define ACT_RKNN_HAVE_FLOAT16 0
#endif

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

#if ACT_RKNN_HAVE_FLOAT16
static void cleanup_zero_copy(RknnPriv *p)
{
    for (int i = 0; i < 2; ++i) {
        if (p->in_mem[i]) {
            rknn_destroy_mem(p->ctx, p->in_mem[i]);
            p->in_mem[i] = NULL;
        }
    }
    p->zero_copy_inputs = 0;
}

/* 可选优化：若模型原生输入为 NHWC fp16，则使用持久化 rknn_tensor_mem
 * 直接写入并 mem_sync，绕开每帧 rknn_inputs_set 的布局/类型转换开销。
 * 在调用 rknn_set_io_mem 之前条件不满足可安全退回标准 rknn_inputs_set 路径；
 * 一旦开始绑定，任何 set_io_mem 失败都返回 -1 终止初始化，避免部分绑定后
 * 回退到与已绑定通道冲突的状态。 */
static int setup_zero_copy(ActBackend *self)
{
    RknnPriv *p = self->priv;
    rknn_tensor_attr attr[2];
    memset(attr, 0, sizeof(attr));
    for (uint32_t i = 0; i < 2; ++i) {
        attr[i].index = i;
        if (rknn_query(p->ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &attr[i],
                       sizeof(attr[i])) != RKNN_SUCC) {
            return 0;
        }
    }
    static const uint32_t want_img[4] = {1, 224, 224, 3};
    static const uint32_t want_state[2] = {1, STATE_DIM};
    if (attr[0].type != RKNN_TENSOR_FLOAT16 ||
        attr[0].fmt != RKNN_TENSOR_NHWC ||
        !dims_equal(&attr[0], want_img, 4) ||
        attr[0].size < IMAGE_ELEMS * sizeof(uint16_t) ||
        attr[1].type != RKNN_TENSOR_FLOAT16 ||
        !dims_equal(&attr[1], want_state, 2) ||
        attr[1].size < STATE_DIM * sizeof(uint16_t)) {
        return 0;
    }

    rknn_tensor_mem *m0 = rknn_create_mem(p->ctx, attr[0].size);
    rknn_tensor_mem *m1 = rknn_create_mem(p->ctx, attr[1].size);
    if (!m0 || !m1) {
        if (m0) rknn_destroy_mem(p->ctx, m0);
        if (m1) rknn_destroy_mem(p->ctx, m1);
        return 0;
    }
    p->in_mem[0] = m0;
    p->in_mem[1] = m1;

    rknn_tensor_attr a0 = attr[0];
    rknn_tensor_attr a1 = attr[1];
    a0.pass_through = 1;
    a0.type = RKNN_TENSOR_FLOAT16;
    a0.fmt = RKNN_TENSOR_NHWC;
    a1.pass_through = 1;
    a1.type = RKNN_TENSOR_FLOAT16;
    a1.fmt = RKNN_TENSOR_NCHW;
    int ret0 = rknn_set_io_mem(p->ctx, m0, &a0);
    if (ret0 != RKNN_SUCC) {
        cleanup_zero_copy(p);
        fprintf(stderr,
                "[rknn] rknn_set_io_mem(image) -> %s (%d)，停止初始化以避免部分绑定"
                "状态\n", rknn_err(ret0), ret0);
        return -1;
    }
    int ret1 = rknn_set_io_mem(p->ctx, m1, &a1);
    if (ret1 != RKNN_SUCC) {
        cleanup_zero_copy(p);
        fprintf(stderr,
                "[rknn] rknn_set_io_mem(state) -> %s (%d)，停止初始化以避免部分绑定"
                "状态\n", rknn_err(ret1), ret1);
        return -1;
    }
    p->zero_copy_inputs = 1;
    fprintf(stderr, "[rknn] zero-copy FP16 NHWC input enabled\n");
    return 0;
}
#else
static void cleanup_zero_copy(RknnPriv *p) { (void)p; }
static int setup_zero_copy(ActBackend *self) { (void)self; return 0; }
#endif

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
    if (setup_zero_copy(self) != 0) {
        return -1;
    }
    return 0;
}

static int rknn_run_backend(ActBackend *self, const float *image,
                            const float *state, float *action_out)
{
    RknnPriv *p = self->priv;

    /* 输入顺序与导出时的 input_names 一致：image, state。 */
    int used_zero_copy = 0;
#if ACT_RKNN_HAVE_FLOAT16
    if (p->zero_copy_inputs && p->in_mem[0] && p->in_mem[1] &&
        p->in_mem[0]->virt_addr && p->in_mem[1]->virt_addr) {
        _Float16 *img = (_Float16 *)p->in_mem[0]->virt_addr;
        _Float16 *st = (_Float16 *)p->in_mem[1]->virt_addr;
        const int plane = 224 * 224;
        /* 零拷贝路径自带一次布局转换：preprocess 输出是 CHW float32
         * [3][224][224]，而模型原生输入是 NHWC fp16 [1,224,224,3]。
         * 这里逐平面交织写入 NPU 内存，相当于 NCHW→NHWC 转置 + fp16 量化，
         * 换取绕开 rknn_inputs_set 的逐帧转换开销。 */
        for (int i = 0; i < plane; ++i) {
            img[i * 3 + 0] = (_Float16)image[i];
            img[i * 3 + 1] = (_Float16)image[plane + i];
            img[i * 3 + 2] = (_Float16)image[2 * plane + i];
        }
        for (int c = 0; c < STATE_DIM; ++c) st[c] = (_Float16)state[c];
        /* 写入共享内存后必须 mem_sync 刷到设备可见，否则 NPU 可能读到
         * 上一帧的陈旧数据——这是零拷贝路径独有的正确性约束。 */
        RKNN_TRY(self, rknn_mem_sync(p->ctx, p->in_mem[0],
                                     RKNN_MEMORY_SYNC_TO_DEVICE));
        RKNN_TRY(self, rknn_mem_sync(p->ctx, p->in_mem[1],
                                     RKNN_MEMORY_SYNC_TO_DEVICE));
        used_zero_copy = 1;
    }
#endif
    if (!used_zero_copy) {
        /* 标准路径契约：以 RKNN_TENSOR_FLOAT32 + NCHW 交入，由运行时完成
         * fp16/布局转换；输出 want_float=1 让 fp16 模型回吐 float32，
         * 保证与 ORT 主机参考后端有相同的数值接口。 */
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
    }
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
        if (p->inited) {
            for (int i = 0; i < 2; ++i) {
                if (p->in_mem[i]) rknn_destroy_mem(p->ctx, p->in_mem[i]);
            }
            rknn_destroy(p->ctx);
        }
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
