/* stub_backend.c —— CLI 单元测试用无外部依赖后端（不做真实推理） */
#include "act_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int unused;
} StubPriv;

static int stub_init(ActBackend *self, const char *model_path, int core_mask)
{
    (void)self;
    (void)model_path;
    (void)core_mask;
    return 0;
}

static int stub_run(ActBackend *self, const float *image, const float *state,
                    float *action_out)
{
    (void)self;
    (void)image;
    (void)state;
    float value = 1.0f;
    const char *mode = getenv("ACT_STUB_ACTION");
    if (mode && strcmp(mode, "nan") == 0) value = NAN;
    else if (mode && strcmp(mode, "inf") == 0) value = INFINITY;
    else if (mode && strcmp(mode, "huge") == 0) value = 3.0e38f;
    for (int i = 0; i < 8 * 3; ++i) action_out[i] = value;
    return 0;
}

static void stub_reset(ActBackend *self) { (void)self; }

static void stub_destroy(ActBackend *self)
{
    free(self->priv);
    free(self);
}

ActBackend *act_backend_ort_create(void)
{
    ActBackend *b = calloc(1, sizeof(*b));
    StubPriv *p = calloc(1, sizeof(*p));
    if (!b || !p) {
        free(b);
        free(p);
        return NULL;
    }
    b->name = "stub";
    b->priv = p;
    b->init = stub_init;
    b->run = stub_run;
    b->reset = stub_reset;
    b->destroy = stub_destroy;
    return b;
}
