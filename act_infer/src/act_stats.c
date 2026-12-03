/* act_stats.c —— 一个只针对官方 stats.json 结构的最小 JSON 读取器
 *
 * stats.json 形如：
 *   { "observation.state": {"q01": [...], "q99": [...]},
 *     "action":            {"q01": [...], "q99": [...]} }
 * 不引入第三方 JSON 库，板上不需要额外依赖。
 */

#include "act_stats.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_all(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    if (n <= 0) {
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)n + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

/* 找到 "key" 之后第一次出现的 "sub" 的数组，读取最多 max 个 float */
static int read_array_after(const char *text, const char *key,
                            const char *sub, float *out, int max)
{
    const char *p = strstr(text, key);
    if (!p) return -1;
    p = strstr(p, sub);
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    ++p;
    int n = 0;
    while (*p && *p != ']' && n < max) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (*p == ']' || !*p) break;
        char *end = NULL;
        double v = strtod(p, &end);
        if (end == p) return -1;
        out[n++] = (float)v;
        p = end;
    }
    return n;
}

int act_stats_load(const char *path, ActStats *out)
{
    char *text = read_all(path);
    if (!text) {
        fprintf(stderr, "无法读取 stats 文件: %s\n", path);
        return -1;
    }
    int ok = 1;
    ok &= read_array_after(text, "\"observation.state\"", "\"q01\"",
                           out->state_q01, ACT_STATE_DIM) == ACT_STATE_DIM;
    ok &= read_array_after(text, "\"observation.state\"", "\"q99\"",
                           out->state_q99, ACT_STATE_DIM) == ACT_STATE_DIM;
    ok &= read_array_after(text, "\"action\"", "\"q01\"",
                           out->action_q01, ACT_ACTION_DIM) == ACT_ACTION_DIM;
    ok &= read_array_after(text, "\"action\"", "\"q99\"",
                           out->action_q99, ACT_ACTION_DIM) == ACT_ACTION_DIM;
    free(text);
    if (!ok) {
        fprintf(stderr, "stats 文件字段不完整: %s\n", path);
        return -1;
    }
    return 0;
}
