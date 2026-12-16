/* act_preprocess.c —— JPEG 解码、PIL 兼容双线性缩放、ImageNet 归一化、状态归一化 */

#include "act_preprocess.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

/* 正常帧为 320x240；对异常超大尺寸设上限，避免超大中间缓冲/乘法溢出。 */
#define ACT_MAX_INPUT_DIM 65536

static const float MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float STD[3] = {0.229f, 0.224f, 0.225f};

unsigned char *act_load_image(const char *path, int *width, int *height,
                             int *channels)
{
    int w = 0, h = 0, c = 0;
    unsigned char *data = stbi_load(path, &w, &h, &c, 3);
    if (!data) {
        return NULL;
    }
    if (width) *width = w;
    if (height) *height = h;
    if (channels) *channels = 3;
    return data;
}

void act_free_image(unsigned char *data) { stbi_image_free(data); }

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

/* 生成定点系数与每个输出像素的起始下标 */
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
    size_t kdf_count = 0, kdf_bytes = 0, kk_bytes = 0;
    if (mul_size((size_t)out_len, 2, &bounds_count) != 0 ||
        mul_size(bounds_count, sizeof(int), &bounds_bytes) != 0 ||
        mul_size((size_t)out_len, (size_t)ksize, &kdf_count) != 0 ||
        mul_size(kdf_count, sizeof(double), &kdf_bytes) != 0 ||
        mul_size(kdf_count, sizeof(int), &kk_bytes) != 0) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }

    int *bounds = alloc_fn(bounds_bytes);
    double *kdf = alloc_fn(kdf_bytes);
    int *kk = alloc_fn(kk_bytes);
    if (!bounds || !kdf || !kk) {
        if (bounds) free_fn(bounds);
        if (kdf) free_fn(kdf);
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
            free_fn(kdf);
            free_fn(kk);
            return ACT_PREPROCESS_ERR_OVERFLOW;
        }
        double *kd = kdf + (size_t)o * ksize;
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            /* bilinear: filter(t) = 1 - |t| */
            double t = (x + xmin - center + 0.5) * inv_filterscale;
            double w = 1.0 - fabs(t);
            if (w < 0.0) w = 0.0;
            kd[x] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < xmax; ++x) kd[x] /= ww;
        }
        for (int x = xmax; x < ksize; ++x) kd[x] = 0.0;

        int *k = kk + (size_t)o * ksize;
        for (int x = 0; x < ksize; ++x) {
            double w = kd[x] * (double)(1 << PRECISION_BITS);
            k[x] = w < 0 ? (int)(-0.5 + w) : (int)(0.5 + w);
        }
        bounds[o * 2 + 0] = xmin;
        bounds[o * 2 + 1] = xmax;
    }

    free_fn(kdf);
    *ksize_out = ksize;
    *bounds_out = bounds;
    *kk_out = kk;
    return ACT_PREPROCESS_OK;
}

static int resample_pass(const unsigned char *src, int sw, int sh, int ch,
                         unsigned char *dst, int dw, int dh, int horizontal,
                         act_alloc_fn alloc_fn, act_free_fn free_fn)
{
    const int in_len = horizontal ? sw : sh;
    const int out_len = horizontal ? dw : dh;
    const int other = horizontal ? sh : sw;

    int ksize = 0;
    int *bounds = NULL;
    int *kk = NULL;
    int rc = precompute_coeffs(in_len, out_len, &ksize, &bounds, &kk,
                               alloc_fn, free_fn);
    if (rc != ACT_PREPROCESS_OK) {
        return rc;
    }

    for (int o = 0; o < out_len; ++o) {
        const int xmin = bounds[o * 2 + 0];
        const int xmax = bounds[o * 2 + 1];
        const int *k = kk + (size_t)o * ksize;
        for (int p = 0; p < other; ++p) {
            const unsigned char *base =
                horizontal ? src + ((size_t)p * sw + xmin) * ch
                           : src + ((size_t)xmin * sw + p) * ch;
            const size_t stride = horizontal ? (size_t)ch : (size_t)sw * ch;
            unsigned char *out =
                horizontal ? dst + ((size_t)p * dw + o) * ch
                           : dst + ((size_t)o * dw + p) * ch;
            for (int c = 0; c < ch; ++c) {
                int ss = 1 << (PRECISION_BITS - 1);
                for (int x = 0; x < xmax; ++x) {
                    ss += (int)base[(size_t)x * stride + c] * k[x];
                }
                out[c] = clip8_fixed(ss);
            }
        }
    }

    free_fn(bounds);
    free_fn(kk);
    return ACT_PREPROCESS_OK;
}

static int resize_bilinear(const unsigned char *src, int sw, int sh, int ch,
                           unsigned char *dst, int dw, int dh,
                           act_alloc_fn alloc_fn, act_free_fn free_fn)
{
    if (!src || !dst || sw <= 0 || sh <= 0 || ch <= 0 || dw <= 0 || dh <= 0) {
        return ACT_PREPROCESS_ERR_ARG;
    }
    size_t tmp_elems = 0, tmp_bytes = 0;
    if (mul_size((size_t)dw, (size_t)sh, &tmp_elems) != 0 ||
        mul_size(tmp_elems, (size_t)ch, &tmp_bytes) != 0) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }
    unsigned char *tmp = alloc_fn(tmp_bytes);
    if (!tmp) {
        return ACT_PREPROCESS_ERR_NOMEM;
    }
    int rc = resample_pass(src, sw, sh, ch, tmp, dw, sh, 1, alloc_fn, free_fn);
    if (rc == ACT_PREPROCESS_OK) {
        rc = resample_pass(tmp, dw, sh, ch, dst, dw, dh, 0, alloc_fn, free_fn);
    }
    free_fn(tmp);
    return rc;
}

int act_preprocess_with_alloc(const unsigned char *src, int w, int h,
                              int channels, float *dst,
                              act_alloc_fn alloc_fn, act_free_fn free_fn)
{
    if (!src || !dst || w <= 0 || h <= 0 || channels != ACT_IMAGE_C ||
        !alloc_fn || !free_fn) {
        return ACT_PREPROCESS_ERR_ARG;
    }
    if (w > ACT_MAX_INPUT_DIM || h > ACT_MAX_INPUT_DIM) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }
    size_t resized_bytes = 0;
    size_t pixels = 0;
    if (mul_size((size_t)ACT_IMAGE_W, (size_t)ACT_IMAGE_H, &pixels) != 0 ||
        mul_size(pixels, (size_t)ACT_IMAGE_C, &resized_bytes) != 0) {
        return ACT_PREPROCESS_ERR_OVERFLOW;
    }
    unsigned char *resized = alloc_fn(resized_bytes);
    if (!resized) {
        return ACT_PREPROCESS_ERR_NOMEM;
    }
    int rc = ACT_PREPROCESS_OK;
    if (w == ACT_IMAGE_W && h == ACT_IMAGE_H) {
        memcpy(resized, src, resized_bytes);
    } else {
        rc = resize_bilinear(src, w, h, ACT_IMAGE_C, resized, ACT_IMAGE_W,
                             ACT_IMAGE_H, alloc_fn, free_fn);
    }
    if (rc != ACT_PREPROCESS_OK) {
        free_fn(resized);
        return rc;
    }

    for (int y = 0; y < ACT_IMAGE_H; ++y) {
        for (int x = 0; x < ACT_IMAGE_W; ++x) {
            const unsigned char *p = resized + ((size_t)y * ACT_IMAGE_W + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = (float)p[c] / 255.0f;
                dst[(size_t)c * ACT_IMAGE_H * ACT_IMAGE_W +
                    (size_t)y * ACT_IMAGE_W + x] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    free_fn(resized);
    return ACT_PREPROCESS_OK;
}

int act_preprocess(const unsigned char *src, int w, int h, int channels,
                   float *dst)
{
    return act_preprocess_with_alloc(src, w, h, channels, dst, malloc, free);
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
    if (fabsf(left - right) < 1e-6f) {
        return "straight";
    }
    return left > right ? "right" : "left";
}
