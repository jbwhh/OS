/* act_backend.h —— 推理后端统一接口（ORT / RKNN） */
#ifndef ACT_BACKEND_H
#define ACT_BACKEND_H

#include <stddef.h>

struct ActBackend;
typedef struct ActBackend ActBackend;

struct ActBackend {
    /* 加载模型；成功返回 0 */
    int (*init)(ActBackend *self, const char *model_path, int core_mask);
    /* 单次推理：image CHW float32 [1,1,3,224,224]（已归一化），
     * state 已归一化 [2]，输出动作 chunk（归一化）[8*3]。 */
    int (*run)(ActBackend *self, const float *image, const float *state,
               float *action_out);
    /* 清空内部状态（例如 RKNN 的输入缓存） */
    void (*reset)(ActBackend *self);
    void (*destroy)(ActBackend *self);
    const char *name;
    void *priv;
};

/* 由后端实现提供 */
#ifdef ACT_WITH_ORT
ActBackend *act_backend_ort_create(void);
#endif
#ifdef ACT_WITH_RKNN
ActBackend *act_backend_rknn_create(void);
#endif

#endif /* ACT_BACKEND_H */
