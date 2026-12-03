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

/* 解 JPEG/PNG 到 RGB8，返回 malloc 的缓冲区，失败返回 NULL。
 * width/height/channels 可为 NULL。 */
unsigned char *act_load_image(const char *path, int *width, int *height, int *channels);

/* 释放 act_load_image 的返回值 */
void act_free_image(unsigned char *data);

/* 缩放 + 归一化：src RGB8 HWC (w x h) -> dst CHW float32 [3][224][224]。
 * 使用双线性插值并在缩小时做抗锯齿（与 torchvision Resize 相近）。 */
void act_preprocess(const unsigned char *src, int w, int h, int channels,
                    float *dst);

/* 状态归一化：2*(x-q01)/(q99-q01) - 1，q01/q99 为 stats.json 的 observation.state */
void act_normalize_state(const float *raw, int dim,
                         const float *q01, const float *q99, float *out);

/* 动作反归一化：(a+1)/2*(q99-q01) + q01 */
void act_denormalize_action(const float *norm, int total,
                            const float *q01, const float *q99, float *out);

/* 差速小车转向判定：左右轮速差 -> left / right / straight */
const char *act_direction(const float *first_step, int action_dim);

#endif /* ACT_PREPROCESS_H */
