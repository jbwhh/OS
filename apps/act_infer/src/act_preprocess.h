/*
 * act_preprocess.h —— 板上图像预处理与状态归一化
 *
 * 与官方 infer.ipynb 对齐：
 *   resize 320x240 -> 224x224（双线性，缩小时抗锯齿）
 *   ToTensor：HWC uint8 -> CHW float32 / 255
 *   Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
 */
#ifndef ACT_PREPROCESS_H
#define ACT_PREPROCESS_H

#include <stddef.h>

#define ACT_IMAGE_H 224
#define ACT_IMAGE_W 224
#define ACT_IMAGE_C 3

#define ACT_PREPROCESS_OK 0
#define ACT_PREPROCESS_ERR_ARG (-1)
#define ACT_PREPROCESS_ERR_NOMEM (-2)
#define ACT_PREPROCESS_ERR_OVERFLOW (-3)

typedef void *(*act_alloc_fn)(size_t size);
typedef void (*act_free_fn)(void *ptr);

/* 解码图像为 RGB8，返回 malloc 的缓冲区，失败返回 NULL。
 * width/height/channels 可为 NULL。
 * 支持格式随构建而异：默认构建（ACT_USE_LIBJPEG=ON）走 libjpeg，仅支持
 * JPEG；未启用 libjpeg 时走 stb_image 回退，支持 JPEG/PNG。输入任一边
 * 超过 ACT_MAX_INPUT_DIM（65536）将被拒绝。 */
unsigned char *act_load_image(const char *path, int *width, int *height, int *channels);

/* 释放 act_load_image 的返回值（内部按构建路径选择匹配的分配器） */
void act_free_image(unsigned char *data);

/* 缩放 + 归一化：src RGB8 HWC (w x h) -> dst CHW float32 [3][224][224]。
 * 使用双线性插值并在缩小时做抗锯齿（与 torchvision Resize 相近）。
 * 成功返回 ACT_PREPROCESS_OK，失败返回负状态码且不保留已分配缓冲区。
 * 线程安全性：内部用函数级 static 缓存最近一次尺寸的系数表/中间缓冲，
 * 连续同尺寸帧不重复分配。当前 act_main 中只有批量模式的 producer 线程
 * （或单图模式的主线程）调用本函数，两条路径互斥，缓存无并发访问；
 * 多线程同时调用本函数不安全。 */
int act_preprocess(const unsigned char *src, int w, int h, int channels,
                   float *dst);

/* 同 act_preprocess，但使用可注入的分配器（用于单测分配失败路径）。 */
int act_preprocess_with_alloc(const unsigned char *src, int w, int h,
                              int channels, float *dst,
                              act_alloc_fn alloc_fn, act_free_fn free_fn);

/* 状态归一化：2*(x-q01)/(q99-q01) - 1，q01/q99 为 stats.json 的 observation.state */
void act_normalize_state(const float *raw, int dim,
                         const float *q01, const float *q99, float *out);

/* 动作反归一化：(a+1)/2*(q99-q01) + q01 */
void act_denormalize_action(const float *norm, int total,
                            const float *q01, const float *q99, float *out);

/* 差速小车转向判定：左右轮速差 -> left / right / straight；
 * 首步含 NaN/Inf 或 action_dim < 2 时返回 "unknown"（与 Python 参考口径一致） */
const char *act_direction(const float *first_step, int action_dim);

#endif /* ACT_PREPROCESS_H */
