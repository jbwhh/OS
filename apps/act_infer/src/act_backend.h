/* act_backend.h —— 推理后端统一接口（ORT / RKNN） */
#ifndef ACT_BACKEND_H
#define ACT_BACKEND_H

#include <stddef.h>

struct ActBackend;
typedef struct ActBackend ActBackend;

/* 后端生命周期与内存约定：
 *  - create() 返回的对象由调用方持有，最终必须经 destroy() 释放。
 *  - init() 失败时，调用方仍应调用 destroy()：后端已分配的部分资源由
 *    destroy 统一清理（ORT 的 env/session、RKNN 的 ctx 等）。
 *  - run() 的 image/state 由调用方提供（后端零拷贝读取，不接管其所有权），
 *    action_out 由调用方提供缓冲，后端写入归一化动作 chunk。
 *  - 各后端均为单线程设计，不可重入。 */
struct ActBackend {
    /* 加载模型并校验输入/输出名称、形状、dtype；成功返回 0，失败返回 -1。
     * 失败时由调用方负责 destroy（见上方契约）。 */
    int (*init)(ActBackend *self, const char *model_path, int core_mask);
    /* 单次推理：image CHW float32 [1,1,3,224,224]（已归一化），
     * state 已归一化 [2]，输出动作 chunk（归一化）[8*3]。 */
    int (*run)(ActBackend *self, const float *image, const float *state,
               float *action_out);
    /* 清空内部状态（例如 RKNN 的输入缓存） */
    void (*reset)(ActBackend *self);
    /* 释放后端占用的全部资源（含 init 部分成功的情形）。 */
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
