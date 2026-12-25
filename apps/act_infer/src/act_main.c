/* act_main.c —— ACT 推理程序
 *
 * 完整流水线：JPEG 解码 -> 缩放/归一化 -> 模型推理 -> 动作反归一化 -> 方向判定
 *
 * 用法：
 *   act_infer --backend ort|rknn --model act.onnx --stats stats.json \
 *             --image path/to/frame.jpg [--state 0,0] [--iters N] [--warmup N] \
 *             [--core 1|2|3] [--json]
 *
 * 输出（供脚本解析）：
 *   direction=left
 *   first_step left_vel=-0.001581 right_vel=+0.007236 gripper=+0.000000
 *   inference_ms=... model_load_ms=... memory VmHWM=...kB VmRSS=...kB
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "act_backend.h"
#include "act_preprocess.h"
#include "act_stats.h"

#define ACTION_ELEMS (8 * 3)


static int all_finite(const float *values, int count)
{
    for (int i = 0; i < count; ++i) {
        if (!isfinite(values[i])) {
            return 0;
        }
    }
    return 1;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void read_mem(long *hwm_kb, long *rss_kb)
{
    *hwm_kb = -1;
    *rss_kb = -1;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            sscanf(line + 6, "%ld", hwm_kb);
        } else if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", rss_kb);
        }
    }
    fclose(f);
}

static void usage(const char *argv0)
{
    fprintf(stderr,
            "用法: %s --model <model> --stats <stats.json> --image <frame.jpg>\n"
            "       或  --image-list <file>（每行一个图片路径，模型只加载一次）\n"
            "       [--backend ort|rknn] [--state l,r] [--iters N] [--warmup N]\n"
            "       [--core 1|2|3] [--json]\n",
            argv0);
}

static int parse_int_value(const char *arg, const char *name, long *out)
{
    if (!arg || *arg == '\0') {
        fprintf(stderr, "%s 缺少整数值\n", name);
        return -1;
    }
    if (isspace((unsigned char)arg[0])) {
        fprintf(stderr, "%s 不允许前导空白: \"%s\"\n", name, arg);
        return -1;
    }
    char *end = NULL;
    errno = 0;
    long v = strtol(arg, &end, 10);
    if (end == arg || *end != '\0') {
        fprintf(stderr, "%s 需要合法整数，收到 \"%s\"\n", name, arg);
        return -1;
    }
    if (errno == ERANGE) {
        fprintf(stderr, "%s 数值超出整数范围: \"%s\"\n", name, arg);
        return -1;
    }
    *out = v;
    return 0;
}

/* 严格解析 --state：恰好 dim 个以逗号分隔的有限数值，拒绝空项/多项/尾随垃圾。 */
static int parse_state_arg(const char *arg, float *out, int dim)
{
    if (!arg || *arg == '\0') {
        fprintf(stderr, "--state 不能为空，需要 %d 个以逗号分隔的有限数值（例如 0,0）\n",
                dim);
        return -1;
    }
    const char *p = arg;
    for (int i = 0; i < dim; ++i) {
        if (*p == '\0' || *p == ',') {
            fprintf(stderr, "--state 第 %d 项为空（期望恰好 %d 个数值）: \"%s\"\n",
                    i + 1, dim, arg);
            return -1;
        }
        const char *token_start = p;
        while (*p != '\0' && *p != ',') ++p;
        const char *token_end = p;
        for (const char *q = token_start; q < token_end; ++q) {
            unsigned char ch = (unsigned char)*q;
            if (!(isdigit(ch) || ch == '+' || ch == '-' || ch == '.' ||
                  ch == 'e' || ch == 'E')) {
                fprintf(stderr,
                        "--state 第 %d 项含非法字符（只允许十进制有限数值）: \"%s\"\n",
                        i + 1, arg);
                return -1;
            }
        }
        char *end = NULL;
        errno = 0;
        double v = strtod(token_start, &end);
        if (end != token_end || end == token_start) {
            fprintf(stderr, "--state 第 %d 项不是合法数值: \"%s\"\n", i + 1,
                    arg);
            return -1;
        }
        if (!isfinite(v) || v > (double)FLT_MAX || v < -(double)FLT_MAX) {
            fprintf(stderr,
                    "--state 第 %d 项必须是有限数值（拒绝 NaN/Inf/溢出）: \"%s\"\n",
                    i + 1, arg);
            return -1;
        }
        out[i] = (float)v;

        if (i == dim - 1) {
            if (*token_end == '\0') {
                return 0;
            }
            if (*token_end == ',') {
                fprintf(stderr,
                        "--state 包含多项或尾随逗号（期望恰好 %d 个数值）: \"%s\"\n",
                        dim, arg);
            } else {
                fprintf(stderr, "--state 第 %d 项含尾随字符: \"%s\"\n", dim,
                        arg);
            }
            return -1;
        }
        if (*token_end != ',') {
            if (*token_end == '\0') {
                fprintf(stderr,
                        "--state 缺少数值（期望恰好 %d 个，实际仅 %d 个）: \"%s\"\n",
                        dim, i + 1, arg);
            } else {
                fprintf(stderr,
                        "--state 第 %d 项后缺少逗号或含尾随字符: \"%s\"\n",
                        i + 1, arg);
            }
            return -1;
        }
        p = token_end + 1;
        if (*p == '\0') {
            fprintf(stderr, "--state 第 %d 项为空（尾随逗号）: \"%s\"\n", i + 2,
                    arg);
            return -1;
        }
    }
    return 0;
}

/* JSON 字符串转义：路径里可能有引号/反斜杠/控制字符，直接打印会破坏 JSON */
static void print_json_string(const char *s)
{
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; p && *p; ++p) {
        switch (*p) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (*p < 0x20) printf("\\u%04x", *p);
                else putchar(*p);
        }
    }
    putchar('"');
}

static void output_result(int json, const char *backend_name,
                          const char *image_path, double preprocess_ms,
                          double load_ms, double run_ms, int iters,
                          const char *dir, const float *action,
                          long hwm, long rss)
{
    if (json) {
        printf("{\"backend\":");
        print_json_string(backend_name);
        printf(",\"image\":");
        print_json_string(image_path);
        printf(",\"preprocess_ms\":%.3f,"
               "\"model_load_ms\":%.3f,\"inference_ms\":%.3f,\"iters\":%d,"
               "\"direction\":\"%s\",\"first_step\":[%.8f,%.8f,%.8f],"
               "\"vmhwm_kb\":%ld,\"vmrss_kb\":%ld,\"action_chunk\":[",
               preprocess_ms, load_ms, run_ms / iters, iters, dir,
               action[0], action[1], action[2], hwm, rss);
        for (int i = 0; i < ACTION_ELEMS; ++i) {
            printf("%.8f%s", action[i], i + 1 < ACTION_ELEMS ? "," : "");
        }
        printf("]}\n");
    } else {
        printf("backend=%s image=%s\n", backend_name, image_path);
        printf("preprocess_ms=%.1f\n", preprocess_ms);
        printf("model_load_ms=%.1f\n", load_ms);
        printf("inference_ms=%.1f (iters=%d, avg=%.1f)\n", run_ms, iters,
               run_ms / iters);
        printf("first_step left_vel=%+.6f right_vel=%+.6f gripper=%+.6f\n",
               action[0], action[1], action[2]);
        printf("direction=%s\n", dir);
        printf("memory VmHWM=%ldkB VmRSS=%ldkB\n", hwm, rss);
        printf("action_chunk:\n");
        for (int t = 0; t < 8; ++t) {
            printf("  [%d] %+.6f %+.6f %+.6f\n", t,
                   action[t * 3], action[t * 3 + 1], action[t * 3 + 2]);
        }
    }
}

static void report_image_error(int json, const char *image_path,
                               const char *message)
{
    if (json) {
        printf("{\"image\":");
        print_json_string(image_path);
        printf(",\"error\":");
        print_json_string(message);
        printf("}\n");
        fflush(stdout);
    } else {
        fprintf(stderr, "%s: %s\n", image_path, message);
    }
}

static ActBackend *create_backend(const char *backend_name)
{
    ActBackend *backend = NULL;
#ifdef ACT_WITH_RKNN
    if (strcmp(backend_name, "rknn") == 0) {
        backend = act_backend_rknn_create();
    }
#endif
#ifdef ACT_WITH_ORT
    if (!backend && strcmp(backend_name, "ort") == 0) {
        backend = act_backend_ort_create();
    }
#endif
    return backend;
}

typedef struct {
    char *path;
    float *buf;
    int status; /* 0=ok, 1=decode error, 2=preprocess error, 3=oom */
    double preprocess_ms;
} BatchItem;

typedef struct {
    FILE *fp;
    BatchItem items[2];
    float buffers[2][3 * ACT_IMAGE_H * ACT_IMAGE_W];
    int produced;
    int consumed;
    int eof;
    int read_error;
    pthread_mutex_t lock;
    pthread_cond_t not_empty;
    pthread_cond_t not_full;
} BatchPipe;

static void *batch_producer(void *arg)
{
    BatchPipe *pipe = (BatchPipe *)arg;
    char *line = NULL;
    size_t cap = 0;
    ssize_t got;
    while ((got = getline(&line, &cap, pipe->fp)) >= 0) {
        size_t len = (size_t)got;
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) continue;

        pthread_mutex_lock(&pipe->lock);
        while ((pipe->produced - pipe->consumed) >= 2 && !pipe->eof) {
            pthread_cond_wait(&pipe->not_full, &pipe->lock);
        }
        int idx = pipe->produced & 1;
        pthread_mutex_unlock(&pipe->lock);

        BatchItem *it = &pipe->items[idx];
        it->path = strdup(line);
        it->preprocess_ms = 0.0;
        it->status = 0;
        if (!it->path) {
            it->status = 3;
        } else {
            int w = 0, h = 0, c = 0;
            unsigned char *rgb = act_load_image(line, &w, &h, &c);
            if (!rgb) {
                it->status = 1;
            } else {
                double t_pre = now_ms();
                /* act_preprocess 内部有函数级 static 系数表缓存（非线程安全）。
                 * 批量模式下只有本 producer 线程调用它，单图模式只有主线程
                 * 调用，两条路径互斥，因此缓存无并发访问——若未来把预处理
                 * 拆到多个线程，必须先给该缓存加锁或按线程实例化。 */
                int pre_rc = act_preprocess(rgb, w, h, c, it->buf);
                it->preprocess_ms = now_ms() - t_pre;
                act_free_image(rgb);
                if (pre_rc != ACT_PREPROCESS_OK) {
                    it->status = 2;
                }
            }
        }

        pthread_mutex_lock(&pipe->lock);
        pipe->produced++;
        pthread_cond_signal(&pipe->not_empty);
        pthread_mutex_unlock(&pipe->lock);
    }

    int read_error = ferror(pipe->fp) ? 1 : 0;
    free(line);
    pthread_mutex_lock(&pipe->lock);
    pipe->eof = 1;
    pipe->read_error = read_error;
    pthread_cond_broadcast(&pipe->not_empty);
    pthread_cond_broadcast(&pipe->not_full);
    pthread_mutex_unlock(&pipe->lock);
    return NULL;
}

static int run_batch_pipeline(ActBackend *backend, FILE *lf,
                              const char *image_list,
                              const float *norm_state, const ActStats *stats,
                              int iters, int warmup, int json, double load_ms)
{
    BatchPipe *pipe = calloc(1, sizeof(*pipe));
    if (!pipe) {
        fprintf(stderr, "批量预处理缓冲区分配失败\n");
        return 1;
    }
    pipe->fp = lf;
    for (int i = 0; i < 2; ++i) pipe->items[i].buf = pipe->buffers[i];
    if (pthread_mutex_init(&pipe->lock, NULL) != 0) {
        fprintf(stderr, "批量预处理同步对象初始化失败\n");
        free(pipe);
        return 1;
    }
    if (pthread_cond_init(&pipe->not_empty, NULL) != 0) {
        pthread_mutex_destroy(&pipe->lock);
        free(pipe);
        return 1;
    }
    if (pthread_cond_init(&pipe->not_full, NULL) != 0) {
        pthread_cond_destroy(&pipe->not_empty);
        pthread_mutex_destroy(&pipe->lock);
        free(pipe);
        return 1;
    }
    pthread_t tid;
    int prc = pthread_create(&tid, NULL, batch_producer, pipe);
    if (prc != 0) {
        fprintf(stderr, "无法创建批量预处理线程 (%d)\n", prc);
        pthread_cond_destroy(&pipe->not_empty);
        pthread_cond_destroy(&pipe->not_full);
        pthread_mutex_destroy(&pipe->lock);
        free(pipe);
        return 1;
    }

    float norm_action[8 * 3];
    float action[8 * 3];
    int any_error = 0, warmed_up = 0;
    for (;;) {
        pthread_mutex_lock(&pipe->lock);
        while (pipe->consumed == pipe->produced && !pipe->eof) {
            pthread_cond_wait(&pipe->not_empty, &pipe->lock);
        }
        if (pipe->consumed == pipe->produced && pipe->eof) {
            pthread_mutex_unlock(&pipe->lock);
            break;
        }
        int idx = pipe->consumed & 1;
        BatchItem *it = &pipe->items[idx];
        const char *img_path = it->path ? it->path : "(unknown)";
        int status = it->status;
        double preprocess_ms = it->preprocess_ms;
        float *img_buf = it->buf;
        pthread_mutex_unlock(&pipe->lock);

        int item_failed = 0;
        if (status != 0) {
            const char *msg = status == 1 ? "无法解码图像" :
                              status == 2 ? "图像预处理失败" : "内存分配失败";
            report_image_error(json, img_path, msg);
            any_error = 1;
            item_failed = 1;
        }
        if (!item_failed && !warmed_up) {
            int wrc = 0;
            for (int i = 0; i < warmup; ++i) {
                if (backend->run(backend, img_buf, norm_state, norm_action) != 0) {
                    wrc = -1;
                    break;
                }
            }
            warmed_up = 1;
            if (wrc != 0) {
                report_image_error(json, img_path, "预热推理失败");
                any_error = 1;
                item_failed = 1;
            }
        }
        if (!item_failed) {
            double t1 = now_ms();
            int rrc = 0;
            for (int i = 0; i < iters; ++i) {
                if (backend->run(backend, img_buf, norm_state, norm_action) != 0) {
                    rrc = -1;
                    break;
                }
            }
            double run_ms = now_ms() - t1;
            if (rrc != 0) {
                report_image_error(json, img_path, "推理失败");
                any_error = 1;
            } else if (!all_finite(norm_action, ACTION_ELEMS)) {
                report_image_error(json, img_path,
                                   "推理输出含非有限数值（NaN/Inf）");
                any_error = 1;
            } else {
                act_denormalize_action(norm_action, ACTION_ELEMS,
                                       stats->action_q01, stats->action_q99,
                                       action);
                if (!all_finite(action, ACTION_ELEMS)) {
                    report_image_error(json, img_path,
                                       "动作反归一化结果含非有限数值（NaN/Inf）");
                    any_error = 1;
                } else {
                    const char *dir = act_direction(action, ACT_ACTION_DIM);
                    long hwm = -1, rss = -1;
                    read_mem(&hwm, &rss);
                    output_result(json, backend->name, img_path, preprocess_ms,
                                  load_ms, run_ms, iters, dir, action, hwm,
                                  rss);
                    fflush(stdout);
                }
            }
        }

        pthread_mutex_lock(&pipe->lock);
        free(pipe->items[idx].path);
        pipe->items[idx].path = NULL;
        pipe->consumed++;
        pthread_cond_signal(&pipe->not_full);
        pthread_mutex_unlock(&pipe->lock);
    }

    pthread_join(tid, NULL);
    if (pipe->read_error) {
        fprintf(stderr, "读取 image list 失败: %s\n", image_list);
        any_error = 1;
    }
    pthread_cond_destroy(&pipe->not_empty);
    pthread_cond_destroy(&pipe->not_full);
    pthread_mutex_destroy(&pipe->lock);
    free(pipe);
    return any_error ? 1 : 0;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *stats_path = NULL, *image_path = NULL;
    const char *image_list = NULL;
    const char *backend_name = "ort";
    const char *state_arg = "0,0";
    const char *dump_image = NULL;
    int iters = 1, warmup = 0, core = 0, json = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--model 缺少参数值\n"); return 2; }
            model = argv[++i];
        } else if (strcmp(argv[i], "--stats") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--stats 缺少参数值\n"); return 2; }
            stats_path = argv[++i];
        } else if (strcmp(argv[i], "--image") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--image 缺少参数值\n"); return 2; }
            image_path = argv[++i];
        } else if (strcmp(argv[i], "--image-list") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--image-list 缺少参数值\n"); return 2; }
            image_list = argv[++i];
        } else if (strcmp(argv[i], "--backend") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--backend 缺少参数值\n"); return 2; }
            backend_name = argv[++i];
        } else if (strcmp(argv[i], "--state") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--state 缺少参数值\n"); return 2; }
            state_arg = argv[++i];
        } else if (strcmp(argv[i], "--iters") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--iters 缺少参数值\n"); return 2; }
            long v = 0;
            if (parse_int_value(argv[++i], "--iters", &v) != 0) return 2;
            if (v < 1 || v > INT_MAX) {
                fprintf(stderr, "--iters 必须 >= 1（且 <= %d），收到 %ld\n",
                        INT_MAX, v);
                return 2;
            }
            iters = (int)v;
        } else if (strcmp(argv[i], "--warmup") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--warmup 缺少参数值\n"); return 2; }
            long v = 0;
            if (parse_int_value(argv[++i], "--warmup", &v) != 0) return 2;
            if (v < 0 || v > INT_MAX) {
                fprintf(stderr, "--warmup 必须 >= 0（且 <= %d），收到 %ld\n",
                        INT_MAX, v);
                return 2;
            }
            warmup = (int)v;
        } else if (strcmp(argv[i], "--core") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--core 缺少参数值\n"); return 2; }
            long v = 0;
            if (parse_int_value(argv[++i], "--core", &v) != 0) return 2;
            if (v < 1 || v > 3) {
                fprintf(stderr, "--core 必须是 1/2/3 之一，收到 %ld\n", v);
                return 2;
            }
            core = (int)v;
        } else if (strcmp(argv[i], "--dump-image") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--dump-image 缺少参数值\n"); return 2; }
            dump_image = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0) json = 1;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "未知参数: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }
    if (!model || !stats_path || (!image_path && !image_list)) {
        usage(argv[0]);
        return 2;
    }
    if (image_path && image_list) {
        fprintf(stderr, "--image 与 --image-list 不能同时使用\n");
        return 2;
    }
    if (image_list && dump_image) {
        fprintf(stderr, "--dump-image 不能与 --image-list 同时使用\n");
        return 2;
    }

    float raw_state[ACT_STATE_DIM] = {0.f, 0.f};
    if (parse_state_arg(state_arg, raw_state, ACT_STATE_DIM) != 0) {
        return 2;
    }

    /* 阶段 1：加载并严格校验 stats.json 中的归一化参数（q01/q99）。 */
    ActStats stats;
    if (act_stats_load(stats_path, &stats) != 0) {
        return 1;
    }

    float norm_state[ACT_STATE_DIM];
    act_normalize_state(raw_state, ACT_STATE_DIM, stats.state_q01,
                        stats.state_q99, norm_state);

    static float image_buf[3 * ACT_IMAGE_H * ACT_IMAGE_W];

    if (image_list) {
        FILE *lf = fopen(image_list, "rb");
        if (!lf) {
            perror(image_list);
            return 1;
        }
        ActBackend *backend = create_backend(backend_name);
        if (!backend) {
            fprintf(stderr, "无法创建后端 %s（该后端未编译进来）\n", backend_name);
            fclose(lf);
            return 1;
        }
        double t0 = now_ms();
        if (backend->init(backend, model, core) != 0) {
            fprintf(stderr, "后端初始化失败\n");
            backend->destroy(backend);
            fclose(lf);
            return 1;
        }
        double load_ms = now_ms() - t0;
        int brc = run_batch_pipeline(backend, lf, image_list, norm_state, &stats,
                                     iters, warmup, json, load_ms);
        fclose(lf);
        backend->destroy(backend);
        return brc;
    }

    /* 阶段 2：解码 JPEG/PNG 并做 PIL 兼容预处理（缩放 + ImageNet 归一化）。 */
    int w = 0, h = 0, c = 0;
    unsigned char *rgb = act_load_image(image_path, &w, &h, &c);
    if (!rgb) {
        fprintf(stderr, "无法解码图像: %s\n", image_path);
        return 1;
    }
    double t_pre = now_ms();
    int pre_rc = act_preprocess(rgb, w, h, c, image_buf);
    double preprocess_ms = now_ms() - t_pre;
    if (pre_rc != ACT_PREPROCESS_OK) {
        const char *why = "未知错误";
        if (pre_rc == ACT_PREPROCESS_ERR_ARG) why = "输入尺寸或通道非法";
        else if (pre_rc == ACT_PREPROCESS_ERR_NOMEM) why = "内存分配失败";
        else if (pre_rc == ACT_PREPROCESS_ERR_OVERFLOW) why = "尺寸计算溢出";
        fprintf(stderr, "图像预处理失败: %s (w=%d h=%d channels=%d)\n", why,
                w, h, c);
        act_free_image(rgb);
        return 1;
    }
    act_free_image(rgb);

    if (dump_image) {
        FILE *df = fopen(dump_image, "wb");
        if (!df) {
            perror(dump_image);
            return 1;
        }
        size_t n = fwrite(image_buf, sizeof(float), 3 * ACT_IMAGE_H * ACT_IMAGE_W, df);
        fclose(df);
        printf("dumped %zu floats to %s\n", n, dump_image);
    }

    /* 阶段 3：按 --backend 选择并初始化推理后端（ORT 或 RKNN，编译期开关）。
     * 约定：init 失败时由调用方负责 destroy，后端内部已分配资源由其清理。 */
    ActBackend *backend = create_backend(backend_name);
    if (!backend) {
        fprintf(stderr, "无法创建后端 %s（该后端未编译进来）\n", backend_name);
        return 1;
    }

    double t0 = now_ms();
    if (backend->init(backend, model, core) != 0) {
        fprintf(stderr, "后端初始化失败\n");
        backend->destroy(backend);
        return 1;
    }
    double load_ms = now_ms() - t0;

    /* 阶段 4：先 warmup 预热，再按 --iters 计时推理（归一化动作 chunk）。 */
    float norm_action[8 * 3];
    for (int i = 0; i < warmup; ++i) {
        if (backend->run(backend, image_buf, norm_state, norm_action) != 0) {
            fprintf(stderr, "预热推理失败\n");
            backend->destroy(backend);
            return 1;
        }
    }

    double t1 = now_ms();
    for (int i = 0; i < iters; ++i) {
        if (backend->run(backend, image_buf, norm_state, norm_action) != 0) {
            fprintf(stderr, "推理失败\n");
            backend->destroy(backend);
            return 1;
        }
    }
    double run_ms = now_ms() - t1;

    if (!all_finite(norm_action, ACTION_ELEMS)) {
        fprintf(stderr, "推理输出含非有限数值（NaN/Inf），拒绝继续\n");
        backend->destroy(backend);
        return 1;
    }

    /* 阶段 5：动作反归一化、方向判定与结果输出（文本或 JSON）。 */
    float action[8 * 3];
    act_denormalize_action(norm_action, ACTION_ELEMS, stats.action_q01,
                           stats.action_q99, action);
    if (!all_finite(action, ACTION_ELEMS)) {
        fprintf(stderr, "动作反归一化结果含非有限数值（NaN/Inf）\n");
        backend->destroy(backend);
        return 1;
    }
    const char *dir = act_direction(action, ACT_ACTION_DIM);

    long hwm = -1, rss = -1;
    read_mem(&hwm, &rss);

    output_result(json, backend->name, image_path, preprocess_ms, load_ms,
                  run_ms, iters, dir, action, hwm, rss);

    backend->destroy(backend);
    return 0;
}
