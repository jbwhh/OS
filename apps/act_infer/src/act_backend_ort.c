/* act_backend_ort.c —— ONNX Runtime C API 后端（任务三：QEMU / CPU）
 *
 * SPDX-License-Identifier: Apache-2.0
 * 本封装代码为本项目编写，以 Apache-2.0 授权。
 * 第三方依赖声明：调用 Microsoft ONNX Runtime C API（MIT License，
 * Copyright (c) Microsoft Corporation）。头文件与 aarch64 运行库位于
 * third_party/onnxruntime/，MIT 许可全文见 third_party/onnxruntime/LICENSE。
 */

#include "act_backend.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime_c_api.h"

#define IMAGE_ELEMS (1 * 1 * 3 * 224 * 224)
#define STATE_DIM 2
#define ACTION_ELEMS (1 * 8 * 3)
#define MAX_DIMS 16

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

static int ort_report_status(OrtPriv *p, const char *where, OrtStatus *st)
{
    if (st) {
        fprintf(stderr, "[ort] %s: %s\n", where, p->ort->GetErrorMessage(st));
        p->ort->ReleaseStatus(st);
    }
    return -1;
}

#define CHECK_ORT(self, expr)                                                   \
    do {                                                                        \
        OrtStatus *_s = (expr);                                                 \
        if (_s) {                                                               \
            fprintf(stderr, "[ort] %s\n",                                       \
                    ((OrtPriv *)(self)->priv)->ort->GetErrorMessage(_s));      \
            ((OrtPriv *)(self)->priv)->ort->ReleaseStatus(_s);                 \
            return -1;                                                          \
        }                                                                       \
    } while (0)

static const char *ort_dtype_name(ONNXTensorElementDataType type)
{
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "FLOAT";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "DOUBLE";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "FLOAT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "INT8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "UINT8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "INT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "UINT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "INT32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "UINT32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "INT64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "BOOL";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return "STRING";
        default: return "UNKNOWN";
    }
}

static void format_shape(const int64_t *dims, size_t rank, char *buf, size_t cap)
{
    if (!cap) return;
    size_t pos = 0;
    buf[pos++] = '[';
    for (size_t i = 0; i < rank; ++i) {
        int n = snprintf(buf + pos, cap - pos, "%s%lld", i ? "," : "",
                         (long long)dims[i]);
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

static int ort_check_tensor_type(ActBackend *self, const char *role,
                                 const OrtTypeInfo *type_info,
                                 const int64_t *want_dims, size_t want_rank)
{
    OrtPriv *p = self->priv;
    const OrtTensorTypeAndShapeInfo *info = NULL;
    OrtStatus *st = p->ort->CastTypeInfoToTensorInfo(type_info, &info);
    if (st) {
        return ort_report_status(p, "CastTypeInfoToTensorInfo", st);
    }
    if (!info) {
        fprintf(stderr, "[ort] %s is not a tensor type\n", role);
        return -1;
    }

    ONNXTensorElementDataType elem = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    st = p->ort->GetTensorElementType(info, &elem);
    if (st) {
        return ort_report_status(p, "GetTensorElementType", st);
    }
    if (elem != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        fprintf(stderr,
                "[ort] %s dtype mismatch: expected FLOAT (%d), got %s (%d)\n",
                role, (int)ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                ort_dtype_name(elem), (int)elem);
        return -1;
    }

    size_t rank = 0;
    st = p->ort->GetDimensionsCount(info, &rank);
    if (st) {
        return ort_report_status(p, "GetDimensionsCount", st);
    }
    if (rank > MAX_DIMS) {
        char wantbuf[128];
        format_shape(want_dims, want_rank, wantbuf, sizeof(wantbuf));
        fprintf(stderr,
                "[ort] %s shape mismatch: expected %s (rank %zu), got rank %zu\n",
                role, wantbuf, want_rank, rank);
        return -1;
    }
    int64_t got[MAX_DIMS] = {0};
    if (rank > 0) {
        st = p->ort->GetDimensions(info, got, rank);
        if (st) {
            return ort_report_status(p, "GetDimensions", st);
        }
    }

    int dims_ok = rank == want_rank;
    if (dims_ok) {
        for (size_t i = 0; i < want_rank; ++i) {
            if (got[i] != want_dims[i]) {
                dims_ok = 0;
                break;
            }
        }
    }
    if (!dims_ok) {
        char wantbuf[128], gotbuf[128];
        format_shape(want_dims, want_rank, wantbuf, sizeof(wantbuf));
        format_shape(got, rank, gotbuf, sizeof(gotbuf));
        fprintf(stderr,
                "[ort] %s shape mismatch: expected %s (rank %zu), got %s "
                "(rank %zu)\n",
                role, wantbuf, want_rank, gotbuf, rank);
        return -1;
    }
    return 0;
}

static int ort_init(ActBackend *self, const char *model_path, int core_mask)
{
    (void)core_mask;
    OrtPriv *p = self->priv;
    /* ORT C API 引导约定：必须在创建任何 ORT 对象之前调用
     * OrtGetApiBase()->GetApi(ORT_API_VERSION) 一次性拿到函数表；
     * 编译期 ORT_API_VERSION 与运行库不匹配会在这里失败，而不是
     * 在 CreateSession 里以难排查的方式崩溃。 */
    p->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!p->ort) {
        fprintf(stderr, "[ort] GetApi failed\n");
        return -1;
    }
    CHECK_ORT(self, p->ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "act", &p->env));
    CHECK_ORT(self, p->ort->CreateSessionOptions(&p->opts));
    /* CPU 算子内并行线程数默认 4（与已归档性能数据一致）；可通过
     * ACT_ORT_THREADS 覆盖（例如 QEMU -smp 2 时设为 2）。 */
    int intra_threads = 4;
    const char *env_threads = getenv("ACT_ORT_THREADS");
    if (env_threads && env_threads[0] != '\0') {
        char *end = NULL;
        long v = strtol(env_threads, &end, 10);
        if (end != env_threads && *end == '\0' && v >= 1 && v <= 1024) {
            intra_threads = (int)v;
        } else {
            fprintf(stderr,
                    "[ort] invalid ACT_ORT_THREADS=%s, fallback to %d\n",
                    env_threads, intra_threads);
        }
    }
    CHECK_ORT(self, p->ort->SetIntraOpNumThreads(p->opts, intra_threads));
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
    const char *want_names[2] = {"image", "state"};
    CHECK_ORT(self, p->ort->GetAllocatorWithDefaultOptions(&p->alloc));
    for (size_t i = 0; i < 2; ++i) {
        char *got = NULL;
        CHECK_ORT(self, p->ort->SessionGetInputName(p->session, i, p->alloc,
                                                   &got));
        if (strcmp(got, want_names[i]) != 0) {
            fprintf(stderr,
                    "[ort] input[%zu] name/order mismatch: expected \"%s\", "
                    "got \"%s\"\n",
                    i, want_names[i], got);
            p->alloc->Free(p->alloc, got);
            return -1;
        }
        if (i == 0) {
            p->input_image_name = got;
        } else {
            p->input_state_name = got;
        }
    }
    CHECK_ORT(self, p->ort->SessionGetOutputName(p->session, 0, p->alloc,
                                                &p->output_name));

    /* 输入/输出张量的完整类型与维度校验；任何必需查询失败都终止初始化 */
    static const int64_t image_shape[5] = {1, 1, 3, 224, 224};
    static const int64_t state_shape[2] = {1, STATE_DIM};
    static const int64_t action_shape[3] = {1, 8, 3};
    for (size_t i = 0; i < 2; ++i) {
        OrtTypeInfo *ti = NULL;
        OrtStatus *st = p->ort->SessionGetInputTypeInfo(p->session, i, &ti);
        if (st) {
            return ort_report_status(p, "SessionGetInputTypeInfo", st);
        }
        char role[64];
        snprintf(role, sizeof(role), "input[%zu] (%s)", i, want_names[i]);
        int rc = ort_check_tensor_type(
            self, role, ti, i == 0 ? image_shape : state_shape,
            i == 0 ? 5 : 2);
        p->ort->ReleaseTypeInfo(ti);
        if (rc != 0) {
            return -1;
        }
    }
    {
        OrtTypeInfo *ti = NULL;
        OrtStatus *st = p->ort->SessionGetOutputTypeInfo(p->session, 0, &ti);
        if (st) {
            return ort_report_status(p, "SessionGetOutputTypeInfo", st);
        }
        int rc = ort_check_tensor_type(self, "output[0]", ti, action_shape, 3);
        p->ort->ReleaseTypeInfo(ti);
        if (rc != 0) {
            return -1;
        }
    }
    return 0;
}

static int ort_run(ActBackend *self, const float *image, const float *state,
                   float *action_out)
{
    OrtPriv *p = self->priv;
    int64_t img_shape[5] = {1, 1, 3, 224, 224};
    int64_t st_shape[2] = {1, STATE_DIM};
    static const int64_t out_dims[3] = {1, 8, 3};

    int rc = -1;
    OrtValue *in_img = NULL, *in_st = NULL, *out = NULL;
    OrtTensorTypeAndShapeInfo *info = NULL;
    OrtStatus *st = NULL;
    void *raw = NULL;

    /* 零拷贝封装调用方图像缓冲为 OrtValue（不接管其内存，ReleaseValue 不会释放它）。 */
    st = p->ort->CreateTensorWithDataAsOrtValue(
        p->mem, (void *)image, IMAGE_ELEMS * sizeof(float), img_shape, 5,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_img);
    if (st) {
        ort_report_status(p, "create image tensor", st);
        goto cleanup;
    }
    st = p->ort->CreateTensorWithDataAsOrtValue(
        p->mem, (void *)state, STATE_DIM * sizeof(float), st_shape, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_st);
    if (st) {
        ort_report_status(p, "create state tensor", st);
        goto cleanup;
    }

    const char *in_names[2] = {p->input_image_name, p->input_state_name};
    const OrtValue *in_vals[2] = {in_img, in_st};
    const char *out_names[1] = {p->output_name};

    st = p->ort->Run(p->session, NULL, in_names, in_vals, 2, out_names, 1,
                     &out);
    if (st) {
        ort_report_status(p, "run", st);
        goto cleanup;
    }

    /* 读输出时先做“零拷贝取指针 + dtype/形状校验”，再 memcpy 到调用方
     * 缓冲：action_out 归调用方所有，ORT 输出 OrtValue 在 cleanup 里
     * 释放，因此必须显式拷贝而不是把内部指针透传出去。 */
    st = p->ort->GetTensorMutableData(out, &raw);
    if (st) {
        ort_report_status(p, "GetTensorMutableData", st);
        goto cleanup;
    }
    st = p->ort->GetTensorTypeAndShape(out, &info);
    if (st) {
        ort_report_status(p, "GetTensorTypeAndShape", st);
        goto cleanup;
    }

    ONNXTensorElementDataType elem = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    st = p->ort->GetTensorElementType(info, &elem);
    if (st) {
        ort_report_status(p, "GetTensorElementType", st);
        goto cleanup;
    }
    if (elem != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        fprintf(stderr,
                "[ort] output[0] dtype mismatch: expected FLOAT (%d), got %s "
                "(%d)\n",
                (int)ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                ort_dtype_name(elem), (int)elem);
        goto cleanup;
    }

    size_t rank = 0;
    st = p->ort->GetDimensionsCount(info, &rank);
    if (st) {
        ort_report_status(p, "GetDimensionsCount", st);
        goto cleanup;
    }
    if (rank > MAX_DIMS) {
        fprintf(stderr,
                "[ort] output[0] shape mismatch: expected [1,8,3], got rank %zu\n",
                rank);
        goto cleanup;
    }
    int64_t got_dims[MAX_DIMS] = {0};
    if (rank > 0) {
        st = p->ort->GetDimensions(info, got_dims, rank);
        if (st) {
            ort_report_status(p, "GetDimensions", st);
            goto cleanup;
        }
    }
    int shape_ok = rank == 3;
    if (shape_ok) {
        for (size_t i = 0; i < 3; ++i) {
            if (got_dims[i] != out_dims[i]) {
                shape_ok = 0;
                break;
            }
        }
    }
    if (!shape_ok) {
        char gotbuf[128];
        format_shape(got_dims, rank, gotbuf, sizeof(gotbuf));
        fprintf(stderr,
                "[ort] output[0] shape mismatch: expected [1,8,3], got %s "
                "(rank %zu)\n",
                gotbuf, rank);
        goto cleanup;
    }

    size_t count = 0;
    st = p->ort->GetTensorShapeElementCount(info, &count);
    if (st) {
        ort_report_status(p, "GetTensorShapeElementCount", st);
        goto cleanup;
    }
    if (count != ACTION_ELEMS) {
        fprintf(stderr, "[ort] output element count mismatch: expected %d, got %zu\n",
                ACTION_ELEMS, count);
        goto cleanup;
    }
    memcpy(action_out, raw, ACTION_ELEMS * sizeof(float));
    rc = 0;

cleanup:
    if (info) p->ort->ReleaseTensorTypeAndShapeInfo(info);
    if (out) p->ort->ReleaseValue(out);
    if (in_st) p->ort->ReleaseValue(in_st);
    if (in_img) p->ort->ReleaseValue(in_img);
    return rc;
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
