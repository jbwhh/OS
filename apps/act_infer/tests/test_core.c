/* test_core.c —— 主机端 C 单元测试：stats JSON 严格解析与预处理失败路径 */
#define _POSIX_C_SOURCE 200809L

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "act_preprocess.h"
#include "act_stats.h"

static int failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

static int tmp_index = 0;
static char *write_tmp_json(const char *content)
{
    char *path = malloc(128);
    if (!path) return NULL;
    snprintf(path, 128, "/tmp/act_test_stats_%ld_%d.json", (long)getpid(),
             tmp_index++);
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(path);
        return NULL;
    }
    fwrite(content, 1, strlen(content), f);
    fclose(f);
    return path;
}

/* 期望失败时把 act_stats_load 的 stderr 诊断静音，保持测试输出整洁。 */
static int load_expect(const char *json, int expect_ok, const char *label,
                       const char *stats_path)
{
    char *path = write_tmp_json(json);
    if (!path) {
        CHECK(0, "%s: write temp failed", label);
        return -1;
    }
    int saved_stderr = -1;
    if (!expect_ok) {
        saved_stderr = dup(STDERR_FILENO);
        int nullfd = open("/dev/null", O_WRONLY);
        if (saved_stderr >= 0 && nullfd >= 0) dup2(nullfd, STDERR_FILENO);
        if (nullfd >= 0) close(nullfd);
    }
    ActStats stats;
    memset(&stats, 0, sizeof(stats));
    int rc;
    if (stats_path) {
        rc = act_stats_load(stats_path, &stats);
    } else {
        rc = act_stats_load(path, &stats);
    }
    if (saved_stderr >= 0) {
        dup2(saved_stderr, STDERR_FILENO);
        close(saved_stderr);
    }
    unlink(path);
    free(path);
    CHECK((rc == 0) == (expect_ok != 0), "%s: rc=%d expected %s", label, rc,
          expect_ok ? "success" : "failure");
    if (expect_ok && rc == 0 && !stats_path) {
        /* 基础合法样例的数值检查 */
        CHECK(fabsf(stats.state_q01[0] - (-0.079f)) < 1e-6f,
              "%s: state_q01[0]=%f", label, stats.state_q01[0]);
        CHECK(fabsf(stats.action_q99[0] - 0.2f) < 1e-6f,
              "%s: action_q99[0]=%f", label, stats.action_q99[0]);
    }
    return rc;
}

static void test_stats(const char *official_stats)
{
    const char *base =
        "{"
        "\"observation.state\":{\"q01\":[-0.079,0.0],\"q99\":[0.2,0.2]},"
        "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}"
        "}";
    {
        ActStats stats;
        int rc = act_stats_load(official_stats, &stats);
        CHECK(rc == 0, "official stats load failed: %s", official_stats);
        if (rc == 0) {
            CHECK(fabsf(stats.state_q01[0] - (-0.079f)) < 1e-6f,
                  "official state_q01[0]=%f", stats.state_q01[0]);
            CHECK(stats.state_q01[1] == 0.0f && stats.action_q01[2] == 0.0f,
                  "official zero fields mismatch");
            CHECK(stats.state_q99[0] == 0.2f && stats.action_q99[1] == 0.2f,
                  "official q99 mismatch");
        }
    }
    load_expect(base, 1, "base valid", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "state missing q99 (must not borrow action q99)", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"x\":{\"q99\":[0.2,0.2]}},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "state q99 only nested inside wrong object", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2,0.3]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "state q01/q99 too long", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "state q99 too short", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "action q01 too short", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "action q01 too long", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":\"bad\",\"q99\":[0.2,0.2,0.0]}}",
                0, "action q01 wrong type", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2]}}",
                0, "action q99 wrong type/object", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[1e999,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "non-finite number overflow", NULL);
    load_expect("{\"observation.state\":{\"q01\":[NaN,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "NaN literal invalid JSON", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}"
                " trailing",
                0, "trailing garbage", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}",
                0, "truncated JSON", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[-0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "negative/inverted q99<q01", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[-0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "negative/inverted q99<q01", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.0]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "state zero-width 0/0 at index 1 rejected", NULL);
    load_expect("{\"observation.state\":{\"q01\":[0.0,0.0],"
                "\"q99\":[0.0,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "state zero-width 0/0 at index 0 rejected", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[0.0,0.0,0.0],\"q99\":[0.0,0.2,0.0]}}",
                0, "action zero-width 0/0 at index 0 rejected", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.0,0.0]}}",
                0, "action zero-width 0/0 at index 1 rejected", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.1],\"q99\":[0.2,0.2,0.1]}}",
                0, "action index 2 nonzero zero-width rejected", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.1,0.0],\"q99\":[0.2,0.1,0.0]}}",
                0, "degenerate nonzero q01==q99", NULL);
    load_expect("{\"observation.state\":{\"q01\":[-0.079,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0],"
                "\"q01\":[-0.1,0.0,0.0]}}",
                0, "duplicate field", NULL);
    load_expect("{\"observation.state\":{\"q01\":[00,0.0],"
                "\"q99\":[0.2,0.2]},"
                "\"action\":{\"q01\":[-0.1,0.0,0.0],\"q99\":[0.2,0.2,0.0]}}",
                0, "invalid number leading zero", NULL);
    load_expect("[]", 0, "top-level not object", NULL);
}

static int alloc_calls = 0;
static int live_allocs = 0;
static int fail_at = -1;

static void reset_alloc(void)
{
    alloc_calls = 0;
    live_allocs = 0;
    fail_at = -1;
}

static void *test_alloc(size_t n)
{
    int idx = alloc_calls++;
    if (fail_at >= 0 && idx == fail_at) return NULL;
    void *p = malloc(n);
    if (p) ++live_allocs;
    return p;
}

static void test_free(void *p)
{
    if (p) --live_allocs;
    free(p);
}

static void test_preprocess(void)
{
    const int W = 224, H = 224;
    const size_t NPIX = (size_t)W * H;
    unsigned char *src224 = malloc(NPIX * 3);
    unsigned char *src320 = malloc(320u * 240u * 3u);
    float *dst = malloc(3u * NPIX * sizeof(float));
    CHECK(src224 && src320 && dst, "test buffers allocation failed");
    if (!src224 || !src320 || !dst) {
        free(src224);
        free(src320);
        free(dst);
        return;
    }
    memset(src224, 128, NPIX * 3);
    for (size_t i = 0; i < 320u * 240u * 3u; ++i) {
        src320[i] = (unsigned char)(i % 251u);
    }

    /* 参数错误 */
    reset_alloc();
    CHECK(act_preprocess_with_alloc(NULL, W, H, 3, dst, test_alloc,
                                    test_free) == ACT_PREPROCESS_ERR_ARG,
          "NULL src must be ERR_ARG");
    CHECK(act_preprocess_with_alloc(src224, 0, H, 3, dst, test_alloc,
                                    test_free) == ACT_PREPROCESS_ERR_ARG,
          "w=0 must be ERR_ARG");
    CHECK(act_preprocess_with_alloc(src224, W, -1, 3, dst, test_alloc,
                                    test_free) == ACT_PREPROCESS_ERR_ARG,
          "h=-1 must be ERR_ARG");
    CHECK(act_preprocess_with_alloc(src224, W, H, 4, dst, test_alloc,
                                    test_free) == ACT_PREPROCESS_ERR_ARG,
          "channels!=3 must be ERR_ARG");
    CHECK(act_preprocess_with_alloc(src224, W, H, 3, NULL, test_alloc,
                                    test_free) == ACT_PREPROCESS_ERR_ARG,
          "NULL dst must be ERR_ARG");
    CHECK(live_allocs == 0, "arg errors leaked allocations");

    /* 超大尺寸/乘法溢出防护（不得崩溃/试分配错误大小） */
    reset_alloc();
    int big_rc = act_preprocess_with_alloc(src224, 2147483647, 2147483647, 3,
                                           dst, test_alloc, test_free);
    CHECK(big_rc == ACT_PREPROCESS_ERR_OVERFLOW,
          "huge dims must return overflow, got %d", big_rc);
    CHECK(live_allocs == 0, "overflow path leaked allocations");

    /* 224x224 直通路径：数值与分配计数 */
    reset_alloc();
    int rc = act_preprocess_with_alloc(src224, W, H, 3, dst, test_alloc,
                                       test_free);
    CHECK(rc == ACT_PREPROCESS_OK, "224 path failed rc=%d", rc);
    CHECK(live_allocs == 0, "224 path leaked allocations");
    CHECK(alloc_calls == 1, "224 path should allocate once, got %d",
          alloc_calls);
    float expected0 = ((float)128 / 255.0f - 0.485f) / 0.229f;
    float expected1 = ((float)128 / 255.0f - 0.456f) / 0.224f;
    float expected2 = ((float)128 / 255.0f - 0.406f) / 0.225f;
    CHECK(fabsf(dst[0] - expected0) < 1e-5f, "channel0 mismatch %f vs %f",
          dst[0], expected0);
    CHECK(fabsf(dst[NPIX] - expected1) < 1e-5f, "channel1 mismatch");
    CHECK(fabsf(dst[2 * NPIX] - expected2) < 1e-5f, "channel2 mismatch");

    /* 缩放路径：每次分配失败返回 NOMEM 且不泄漏 */
    reset_alloc();
    rc = act_preprocess_with_alloc(src320, 320, 240, 3, dst, test_alloc,
                                   test_free);
    CHECK(rc == ACT_PREPROCESS_OK, "320x240 path failed rc=%d", rc);
    CHECK(live_allocs == 0, "320x240 success leaked allocations");
    int total_alloc_calls = alloc_calls;
    CHECK(total_alloc_calls >= 2, "320x240 expected multiple allocations, got %d",
          total_alloc_calls);
    for (int k = 0; k < total_alloc_calls; ++k) {
        reset_alloc();
        fail_at = k;
        rc = act_preprocess_with_alloc(src320, 320, 240, 3, dst, test_alloc,
                                       test_free);
        CHECK(rc == ACT_PREPROCESS_ERR_NOMEM,
              "fail_at=%d expected NOMEM, got %d", k, rc);
        CHECK(live_allocs == 0, "fail_at=%d leaked %d allocations", k,
              live_allocs);
    }

    free(src224);
    free(src320);
    free(dst);
}

int main(int argc, char **argv)
{
    const char *stats_path =
        argc > 1 ? argv[1] : "apps/act_infer/assets/stats.json";
    test_stats(stats_path);
    test_preprocess();
    if (failures) {
        fprintf(stderr, "CORE TESTS FAILED: %d failure(s)\n", failures);
        return 1;
    }
    printf("CORE TESTS PASS\n");
    return 0;
}
