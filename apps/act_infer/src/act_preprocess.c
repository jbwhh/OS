/* act_preprocess.c —— JPEG 解码、PIL 兼容双线性缩放、ImageNet 归一化、状态归一化
 *
 * SPDX-License-Identifier: Apache-2.0
 * 本文件为本项目编写的 C 实现，以 Apache-2.0 授权。
 *
 * 第三方组件与算法来源声明（依据竞赛技术方案 3.2 于源码头部注明）：
 *  - JPEG 解码：默认优先使用系统 libjpeg/libjpeg-turbo（与 Pillow/libjpeg 对齐），
 *    未安装 libjpeg 时回退 stb_image.h；可用 CMake -DACT_USE_LIBJPEG=OFF 强制回退。
 *    stb_image.h（作者 Sean Barrett 及贡献者）采用公有领域（Unlicense）或 MIT 双许可；
 *    头文件位于 apps/act_infer/third_party/stb_image.h，保留其原始许可说明。
 *  - 双线性缩放算法规则：参考 Pillow（PIL fork）ImagingResample 的两趟三角滤波、抗锯齿
 *    支撑域与 22 位定点舍入规则。Pillow 遵循 MIT-CMU License，版权归 Secret Labs AB、
 *    Fredrik Lundh 及 Pillow 贡献者所有。本文件未复制 Pillow 源文件。
 */

#include "act_preprocess.h"

#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(ACT_USE_LIBJPEG)
#include <jpeglib.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

/* 正常帧为 320x240；对异常超大尺寸设上限，避免超大中间缓冲/乘法溢出。 */
#define ACT_MAX_INPUT_DIM 65536

static const float MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float STD[3] = {0.229f, 0.224f, 0.225f};

#if defined(ACT_USE_LIBJPEG)
/* libjpeg-turbo 的 IDCT 与 Pillow 所用 libjpeg 一致；错误必须回传 NULL，不能终止进程。 */
typedef struct {
    struct jpeg_error_mgr pub;
    jmp_buf jb;
} ActJpegError;

static void act_jpeg_error_exit(j_common_ptr cinfo)
{
    ActJpegError *err = (ActJpegError *)cinfo->err;
    char msg[JMSG_LENGTH_MAX];
    (*cinfo->err->format_message)(cinfo, msg);
    fprintf(stderr, "[preprocess] JPEG decode error: %s\n", msg);
    longjmp(err->jb, 1);
}

static unsigned char *act_load_image_libjpeg(const char *path, int *width,
                                             int *height, int *channels)
{
    /* C11 7.13.2.1：在 setjmp 之后被修改、又在 longjmp 分支中读取的
     * 非 volatile 自动对象，其值不确定（UB）——该规则字面上覆盖所有
     * 局部自动对象，包括内容已被 jpeg_create_decompress 改写的 cinfo。
     * 缓冲指针与“cinfo 是否已创建”标志是纯标量、必须 volatile；
     * cinfo 的处理与 libjpeg 官方 example.c 相同：地址在 setjmp 前固定，
     * 错误分支仅以 &cinfo 传参调用 destroy，依赖“取地址对象实际驻留
     * 内存”的实现行为。这是业界通行写法，若需严格标准合规，可改为
     * 在 setjmp 前用堆分配 cinfo 并以指针访问。 */
    FILE *fp = NULL;
    unsigned char * volatile data = NULL;
    struct jpeg_decompress_struct cinfo;
    ActJpegError jerr;
    volatile int cinfo_created = 0;

    if (!path) return NULL;
    fp = fopen(path, "rb");
    if (!fp) return NULL;

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = act_jpeg_error_exit;
    if (setjmp(jerr.jb)) {
        if (cinfo_created) jpeg_destroy_decompress(&cinfo);
        free((void *)data);
        fclose(fp);
        return NULL;
    }

    jpeg_create_decompress(&cinfo);
    cinfo_created = 1;
    jpeg_stdio_src(&cinfo, fp);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        longjmp(jerr.jb, 1);
    }
    cinfo.out_color_space = JCS_RGB;
    if (!jpeg_start_decompress(&cinfo)) {
        longjmp(jerr.jb, 1);
    }
    if (cinfo.output_width == 0 || cinfo.output_height == 0 ||
        cinfo.output_width > ACT_MAX_INPUT_DIM ||
        cinfo.output_height > ACT_MAX_INPUT_DIM ||
        cinfo.output_components != 3) {
        longjmp(jerr.jb, 1);
    }
    const size_t row_stride = (size_t)cinfo.output_width * 3u;
    if (row_stride / 3u != cinfo.output_width ||
        (size_t)cinfo.output_height > SIZE_MAX / row_stride) {
        longjmp(jerr.jb, 1);
    }
    data = (unsigned char *)malloc(row_stride * (size_t)cinfo.output_height);
    if (!data) {
        fprintf(stderr, "[preprocess] JPEG output allocation failed\n");
        longjmp(jerr.jb, 1);
    }
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = data + (size_t)cinfo.output_scanline * row_stride;
        if (jpeg_read_scanlines(&cinfo, &row, 1) != 1) {
            longjmp(jerr.jb, 1);
        }
    }
    if (!jpeg_finish_decompress(&cinfo)) {
        longjmp(jerr.jb, 1);
    }
    const int out_w = (int)cinfo.output_width;
    const int out_h = (int)cinfo.output_height;
    jpeg_destroy_decompress(&cinfo);
    fclose(fp);
    if (width) *width = out_w;
    if (height) *height = out_h;
    if (channels) *channels = 3;
    return data;
}
#endif

unsigned char *act_load_image(const char *path, int *width, int *height,
                             int *channels)
{
#if defined(ACT_USE_LIBJPEG)
    return act_load_image_libjpeg(path, width, height, channels);
#else
    int w = 0, h = 0, c = 0;
    /* stb 回退路径与 libjpeg 路径执行同一尺寸上限：先用 stbi_info 仅读
     * 文件头探测尺寸，超限即拒绝，避免“先解出完整像素缓冲再丢弃”的
     * 内存放大（与下方 ACT_MAX_INPUT_DIM 上限保持一致）。 */
    if (!stbi_info(path, &w, &h, &c)) {
        return NULL; /* 与 stbi_load 失败（损坏/不识别）同样返回 NULL */
    }
    if (w <= 0 || h <= 0 || w > ACT_MAX_INPUT_DIM || h > ACT_MAX_INPUT_DIM) {
        fprintf(stderr, "[preprocess] image %dx%d exceeds %d limit\n",
                w, h, ACT_MAX_INPUT_DIM);
        return NULL;
    }
    unsigned char *data = stbi_load(path, &w, &h, &c, 3);
    if (!data) {
        return NULL;
    }
    if (width) *width = w;
    if (height) *height = h;
    if (channels) *channels = 3;
    return data;
#endif
}

void act_free_image(unsigned char *data)
{
    /* stb 路径的缓冲来自 stbi 分配器，libjpeg 路径来自 malloc。
     * STBI_FREE 默认实现恰好是 free，但不应依赖这一巧合：
     * 各自显式走本路径的分配器释放。 */
#if defined(ACT_USE_LIBJPEG)
    free(data);
#else
    stbi_image_free(data);
#endif
}

static int mul_size(size_t a, size_t b, size_t *out)
{
    if (a != 0 && b > SIZE_MAX / a) {
        return -1;
    }
    *out = a * b;
    return 0;
}

/*
 * PIL (libImaging/Resample.c) 逐位兼容的双线性重采样。
 *
 * torchvision.transforms.Resize 作用于 PIL 图像时直接调用 PIL 的
 * img.resize(..., BILINEAR)，因此参考实现实际是 PIL 的两趟三角滤波。
 * 复刻要点（缺一就会差 1~2 个 LSB）：
 *   1. filterscale = max(1, in/out)，support = 1.0 * filterscale
 *      —— 缩小时支撑域放大即抗锯齿
 *   2. ksize = ceil(support) * 2 + 1，系数用 double 计算后归一化
 *   3. 系数以 22 位定点量化：PRECISION_BITS = 32 - 8 - 2 = 22
 *      kk = (int)(±0.5 + w * (1 << 22))，负数用 -0.5，正数用 +0.5
 *   4. 累加起点 ss = 1 << 21（即 0.5 的定点表示），实现 round-half-up
 *   5. clip8 取 (ss >> 22) 并截断到 [0,255]
 *   6. 先水平、再垂直，中间结果量化回 uint8
 */
#define PRECISION_BITS (32 - 8 - 2)

static unsigned char clip8_fixed(int in)
{
    int v = in >> PRECISION_BITS;
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (unsigned char)v;
}

/* 生成定点系数与每个输出像素的起始下标；同时完成权重归一化与定点量化。 */
static int precompute_coeffs(int in_len, int out_len, int *ksize_out,
                             int **bounds_out, int **kk_out,
                             act_alloc_fn alloc_fn, act_free_fn free_fn)
{
    if (in_len <= 0 || out_len <= 0 || !ksize_out || !bounds_out ||
        !kk_out) {
        return ACT_PREPROCESS_ERR_ARG;
    }
    const double scale = (double)in_len / (double)out_len;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = 1.0 * filterscale; /* bilinear 的 support = 1 */
    const double inv_filterscale = 1.0 / filterscale;

    const double ksize_d = ceil(support);
    if (!isfinite(ksize_d) || ksize_d < 1.0 ||
        ksize_d > (double)((INT_MAX - 1) / 2)) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }
    const int ksize = (int)ksize_d * 2 + 1;

    size_t bounds_count = 0, bounds_bytes = 0;
    size_t kk_count = 0, kk_bytes = 0;
    if (mul_size((size_t)out_len, 2, &bounds_count) != 0 ||
        mul_size(bounds_count, sizeof(int), &bounds_bytes) != 0 ||
        mul_size((size_t)out_len, (size_t)ksize, &kk_count) != 0 ||
        mul_size(kk_count, sizeof(int), &kk_bytes) != 0) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }

    int *bounds = alloc_fn(bounds_bytes);
    int *kk = alloc_fn(kk_bytes);
    if (!bounds || !kk) {
        if (bounds) free_fn(bounds);
        if (kk) free_fn(kk);
        return ACT_PREPROCESS_ERR_NOMEM;
    }

    for (int o = 0; o < out_len; ++o) {
        const double center = (o + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        int xmax = (int)(center + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > in_len) xmax = in_len;
        xmax -= xmin;
        if (xmax <= 0) {
            /* 防御：理论上 out_len <= in_len*2 时不会发生 */
            xmin = 0;
            xmax = 1;
        }
        if (xmax > ksize) {
            free_fn(bounds);
            free_fn(kk);
            return ACT_PREPROCESS_ERR_OVERFLOW;
        }
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            double t = (x + xmin - center + 0.5) * inv_filterscale;
            double w = 1.0 - fabs(t);
            if (w < 0.0) w = 0.0;
            ww += w;
        }
        int *k = kk + (size_t)o * ksize;
        for (int x = 0; x < xmax; ++x) {
            double t = (x + xmin - center + 0.5) * inv_filterscale;
            double w = 1.0 - fabs(t);
            if (w < 0.0) w = 0.0;
            double norm = (ww != 0.0) ? (w / ww) : 0.0;
            double q = norm * (double)(1 << PRECISION_BITS);
            k[x] = q < 0 ? (int)(-0.5 + q) : (int)(0.5 + q);
        }
        for (int x = xmax; x < ksize; ++x) k[x] = 0;
        bounds[o * 2 + 0] = xmin;
        bounds[o * 2 + 1] = xmax;
    }

    *ksize_out = ksize;
    *bounds_out = bounds;
    *kk_out = kk;
    return ACT_PREPROCESS_OK;
}

/* 水平方向重采样（PIL 第一趟），一行连续写以改善缓存局部性。 */
typedef struct {
    int w;
    int h;
    int h_ksize;
    int *h_bounds;
    int *h_kk;
    int v_ksize;
    int *v_bounds;
    int *v_kk;
    unsigned char *tmp;
    size_t tmp_bytes;
} PreprocessPlan;

static int normalize_direct(const unsigned char *src, float *dst)
{
    const size_t plane = (size_t)ACT_IMAGE_W * (size_t)ACT_IMAGE_H;
    for (size_t i = 0; i < plane; ++i) {
        const unsigned char *p = src + i * 3;
        for (int c = 0; c < 3; ++c) {
            float v = (float)p[c] / 255.0f;
            dst[(size_t)c * plane + i] = (v - MEAN[c]) / STD[c];
        }
    }
    return ACT_PREPROCESS_OK;
}

static void plan_free(PreprocessPlan *plan, act_free_fn free_fn)
{
    if (plan->h_bounds) free_fn(plan->h_bounds);
    if (plan->h_kk) free_fn(plan->h_kk);
    if (plan->v_bounds) free_fn(plan->v_bounds);
    if (plan->v_kk) free_fn(plan->v_kk);
    if (plan->tmp) free_fn(plan->tmp);
    memset(plan, 0, sizeof(*plan));
}

static int plan_init(PreprocessPlan *plan, int w, int h,
                     act_alloc_fn alloc_fn, act_free_fn free_fn)
{
    memset(plan, 0, sizeof(*plan));
    plan->w = w;
    plan->h = h;
    size_t tmp_elems = 0;
    if (mul_size((size_t)ACT_IMAGE_W, (size_t)h, &tmp_elems) != 0 ||
        mul_size(tmp_elems, (size_t)ACT_IMAGE_C, &plan->tmp_bytes) != 0) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }
    plan->tmp = alloc_fn(plan->tmp_bytes);
    if (!plan->tmp) {
        plan_free(plan, free_fn);
        return ACT_PREPROCESS_ERR_NOMEM;
    }
    int rc = precompute_coeffs(w, ACT_IMAGE_W, &plan->h_ksize,
                               &plan->h_bounds, &plan->h_kk,
                               alloc_fn, free_fn);
    if (rc != ACT_PREPROCESS_OK) {
        plan_free(plan, free_fn);
        return rc;
    }
    rc = precompute_coeffs(h, ACT_IMAGE_H, &plan->v_ksize,
                           &plan->v_bounds, &plan->v_kk,
                           alloc_fn, free_fn);
    if (rc != ACT_PREPROCESS_OK) {
        plan_free(plan, free_fn);
        return rc;
    }
    return ACT_PREPROCESS_OK;
}

static void resample_horizontal_with_coeffs(
    const unsigned char *src, int sw, int sh, int ch,
    unsigned char *dst, int dw, int ksize,
    const int *bounds, const int *kk)
{
    for (int p = 0; p < sh; ++p) {
        const unsigned char *src_row = src + (size_t)p * sw * (size_t)ch;
        unsigned char *dst_row = dst + (size_t)p * dw * (size_t)ch;
        for (int o = 0; o < dw; ++o) {
            const int xmin = bounds[o * 2 + 0];
            const int xmax = bounds[o * 2 + 1];
            const int *k = kk + (size_t)o * ksize;
            if (ch == 3) {
                const unsigned char *base = src_row + (size_t)xmin * 3u;
                int ss0 = 1 << (PRECISION_BITS - 1);
                int ss1 = ss0, ss2 = ss0;
                for (int x = 0; x < xmax; ++x) {
                    const int kx = k[x];
                    ss0 += (int)base[0] * kx;
                    ss1 += (int)base[1] * kx;
                    ss2 += (int)base[2] * kx;
                    base += 3;
                }
                unsigned char *out = dst_row + (size_t)o * 3u;
                out[0] = clip8_fixed(ss0);
                out[1] = clip8_fixed(ss1);
                out[2] = clip8_fixed(ss2);
            } else {
                const unsigned char *base = src_row + (size_t)xmin * (size_t)ch;
                unsigned char *out = dst_row + (size_t)o * (size_t)ch;
                for (int c = 0; c < ch; ++c) {
                    int ss = 1 << (PRECISION_BITS - 1);
                    for (int x = 0; x < xmax; ++x) {
                        ss += (int)base[(size_t)x * (size_t)ch + c] * k[x];
                    }
                    out[c] = clip8_fixed(ss);
                }
            }
        }
    }
}

static void resample_vertical_to_float_with_coeffs(
    const unsigned char *src, int sh, int ch, float *dst, int dw, int dh,
    int ksize, const int *bounds, const int *kk)
{
    (void)sh;
    const size_t plane = (size_t)dw * (size_t)dh;
    const size_t vstride = (size_t)dw * (size_t)ch;
    for (int o = 0; o < dh; ++o) {
        const int xmin = bounds[o * 2 + 0];
        const int xmax = bounds[o * 2 + 1];
        const int *k = kk + (size_t)o * ksize;
        const size_t out_row = (size_t)o * (size_t)dw;
        if (ch == 3) {
            for (int p = 0; p < dw; ++p) {
                int ss0 = 1 << (PRECISION_BITS - 1);
                int ss1 = ss0, ss2 = ss0;
                const unsigned char *base =
                    src + ((size_t)xmin * (size_t)dw + (size_t)p) * 3u;
                for (int x = 0; x < xmax; ++x) {
                    const int kx = k[x];
                    ss0 += (int)base[0] * kx;
                    ss1 += (int)base[1] * kx;
                    ss2 += (int)base[2] * kx;
                    base += vstride;
                }
                float f0 = (float)clip8_fixed(ss0) / 255.0f;
                float f1 = (float)clip8_fixed(ss1) / 255.0f;
                float f2 = (float)clip8_fixed(ss2) / 255.0f;
                dst[out_row + (size_t)p] = (f0 - MEAN[0]) / STD[0];
                dst[plane + out_row + (size_t)p] = (f1 - MEAN[1]) / STD[1];
                dst[2u * plane + out_row + (size_t)p] = (f2 - MEAN[2]) / STD[2];
            }
        } else {
            for (int p = 0; p < dw; ++p) {
                for (int c = 0; c < ch; ++c) {
                    int ss = 1 << (PRECISION_BITS - 1);
                    const unsigned char *base =
                        src + ((size_t)xmin * (size_t)dw + (size_t)p) *
                                  (size_t)ch + (size_t)c;
                    for (int x = 0; x < xmax; ++x) {
                        ss += (int)(*base) * k[x];
                        base += vstride;
                    }
                    float v = (float)clip8_fixed(ss) / 255.0f;
                    dst[(size_t)c * plane + out_row + (size_t)p] =
                        (v - MEAN[c]) / STD[c];
                }
            }
        }
    }
}

static int plan_run(const PreprocessPlan *plan, const unsigned char *src,
                    float *dst)
{
    resample_horizontal_with_coeffs(
        src, plan->w, plan->h, ACT_IMAGE_C, plan->tmp, ACT_IMAGE_W,
        plan->h_ksize, plan->h_bounds, plan->h_kk);
    resample_vertical_to_float_with_coeffs(
        plan->tmp, plan->h, ACT_IMAGE_C, dst, ACT_IMAGE_W, ACT_IMAGE_H,
        plan->v_ksize, plan->v_bounds, plan->v_kk);
    return ACT_PREPROCESS_OK;
}

static int validate_preprocess_args(const unsigned char *src, int w, int h,
                                    int channels, const float *dst)
{
    if (!src || !dst || w <= 0 || h <= 0 || channels != ACT_IMAGE_C) {
        return ACT_PREPROCESS_ERR_ARG;
    }
    if (w > ACT_MAX_INPUT_DIM || h > ACT_MAX_INPUT_DIM) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }
    return ACT_PREPROCESS_OK;
}

int act_preprocess_with_alloc(const unsigned char *src, int w, int h,
                              int channels, float *dst,
                              act_alloc_fn alloc_fn, act_free_fn free_fn)
{
    if (!alloc_fn || !free_fn) {
        return ACT_PREPROCESS_ERR_ARG;
    }
    int rc = validate_preprocess_args(src, w, h, channels, dst);
    if (rc != ACT_PREPROCESS_OK) {
        return rc;
    }
    if (w == ACT_IMAGE_W && h == ACT_IMAGE_H) {
        return normalize_direct(src, dst);
    }
    PreprocessPlan plan;
    rc = plan_init(&plan, w, h, alloc_fn, free_fn);
    if (rc != ACT_PREPROCESS_OK) {
        return rc;
    }
    rc = plan_run(&plan, src, dst);
    plan_free(&plan, free_fn);
    return rc;
}

int act_preprocess(const unsigned char *src, int w, int h, int channels,
                   float *dst)
{
    int rc = validate_preprocess_args(src, w, h, channels, dst);
    if (rc != ACT_PREPROCESS_OK) {
        return rc;
    }
    if (w == ACT_IMAGE_W && h == ACT_IMAGE_H) {
        return normalize_direct(src, dst);
    }
    /* 默认入口缓存最近一次尺寸的系数表与中间缓冲，连续帧推理（批量模式）
     * 不再每帧重复分配/计算；当前 act_main 仅由批量 producer 线程或单图模式
     * 主线程（两条路径互斥）调用，多线程并发调用本函数不安全。 */
    static PreprocessPlan default_plan;
    if (default_plan.tmp == NULL || default_plan.w != w || default_plan.h != h) {
        plan_free(&default_plan, free);
        rc = plan_init(&default_plan, w, h, malloc, free);
        if (rc != ACT_PREPROCESS_OK) {
            return rc;
        }
    }
    return plan_run(&default_plan, src, dst);
}

static float safe_denom(float d) { return d == 0.f ? 1e-8f : d; }

void act_normalize_state(const float *raw, int dim,
                         const float *q01, const float *q99, float *out)
{
    for (int i = 0; i < dim; ++i) {
        float d = safe_denom(q99[i] - q01[i]);
        out[i] = 2.f * (raw[i] - q01[i]) / d - 1.f;
    }
}

void act_denormalize_action(const float *norm, int total,
                            const float *q01, const float *q99, float *out)
{
    for (int i = 0; i < total; ++i) {
        int d = i % 3;
        float denom = safe_denom(q99[d] - q01[d]);
        out[i] = (norm[i] + 1.f) / 2.f * denom + q01[d];
    }
}

const char *act_direction(const float *first_step, int action_dim)
{
    if (action_dim < 2) {
        return "unknown";
    }
    float left = first_step[0];
    float right = first_step[1];
    /* 与 Python 参考 common.direction_of 对齐：NaN/Inf 不允许参与方向判定。
     * 否则 fabsf(NaN-NaN)<eps 与 NaN>right 均为假，会静默返回 "left"。 */
    if (!isfinite(left) || !isfinite(right)) {
        return "unknown";
    }
    if (fabsf(left - right) < 1e-6f) {
        return "straight";
    }
    return left > right ? "right" : "left";
}
