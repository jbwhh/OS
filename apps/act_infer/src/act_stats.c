/* act_stats.c —— 官方 stats.json 的严格轻量 JSON 读取器
 *
 * 不引入第三方 JSON 库，板上不需要额外依赖；按对象层级解析并严格检查语法：
 *   { "observation.state": {"q01": [...], "q99": [...]},
 *     "action":            {"q01": [...], "q99": [...]}, ... }
 * 只接受与定义维度完全一致的数值数组，拒绝缺字段、额外元素、错误类型、
 * 非有限数值和损坏 JSON。
 */

#include "act_stats.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_DEPTH 64
#define ELEM_SECTION_STATE "observation.state"
#define ELEM_SECTION_ACTION "action"

typedef struct {
    const char *p;
    const char *end;
    int depth;
    char *err;
    size_t errcap;
} JsonParser;

static void jp_error(JsonParser *jp, const char *field, const char *fmt, ...)
{
    if (!jp->err || jp->errcap == 0) return;
    int n = snprintf(jp->err, jp->errcap, "%s: ", field);
    if (n < 0 || (size_t)n >= jp->errcap) {
        jp->err[jp->errcap - 1] = '\0';
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(jp->err + n, jp->errcap - (size_t)n, fmt, ap);
    va_end(ap);
}

static void skip_ws(JsonParser *jp)
{
    while (jp->p < jp->end) {
        char c = *jp->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++jp->p;
        } else {
            break;
        }
    }
}

static int expect_char(JsonParser *jp, char c, const char *field)
{
    skip_ws(jp);
    if (jp->p >= jp->end) {
        jp_error(jp, field, "unexpected end of input, expected '%c'", c);
        return -1;
    }
    if (*jp->p != c) {
        jp_error(jp, field, "expected '%c', got 0x%02x", c,
                 (unsigned char)*jp->p);
        return -1;
    }
    ++jp->p;
    return 0;
}

static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* 解析字符串（当前字符应为 '"'）；out 可为 NULL，超出 cap 时截断。 */
static int parse_string(JsonParser *jp, char *out, size_t cap,
                        const char *field)
{
    if (jp->p >= jp->end || *jp->p != '"') {
        jp_error(jp, field, "expected string");
        return -1;
    }
    ++jp->p;
    size_t pos = 0;
    while (jp->p < jp->end) {
        unsigned char c = (unsigned char)*jp->p++;
        if (c == '"') {
            if (out && cap) out[pos < cap ? pos : cap - 1] = '\0';
            return 0;
        }
        if (c < 0x20) {
            jp_error(jp, field, "unescaped control character in string");
            return -1;
        }
        unsigned int cp = c;
        if (c == '\\') {
            if (jp->p >= jp->end) {
                jp_error(jp, field, "unterminated escape in string");
                return -1;
            }
            char e = *jp->p++;
            switch (e) {
                case '"': cp = '"'; break;
                case '\\': cp = '\\'; break;
                case '/': cp = '/'; break;
                case 'b': cp = '\b'; break;
                case 'f': cp = '\f'; break;
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'u': {
                    if (jp->end - jp->p < 4) {
                        jp_error(jp, field, "truncated \\u escape in string");
                        return -1;
                    }
                    unsigned int v = 0;
                    for (int i = 0; i < 4; ++i) {
                        int h = hex_val(jp->p[i]);
                        if (h < 0) {
                            jp_error(jp, field, "invalid \\u escape in string");
                            return -1;
                        }
                        v = (v << 4) | (unsigned int)h;
                    }
                    jp->p += 4;
                    cp = v;
                    break;
                }
                default:
                    jp_error(jp, field, "invalid escape \\%c in string", e);
                    return -1;
            }
        }
        if (out && cap && pos + 1 < cap) {
            /* 目标键均为 ASCII；非 ASCII 转义写入占位符，保留语法检查。 */
            out[pos++] = cp < 0x80 ? (char)cp : '?';
        }
    }
    jp_error(jp, field, "unterminated string");
    return -1;
}

/* 严格按 JSON number 语法解析，并拒绝非有限值/超出 float 范围的数值。 */
static int parse_number(JsonParser *jp, double *val, const char *field)
{
    skip_ws(jp);
    const char *start = jp->p;
    const char *q = start;
    if (q < jp->end && *q == '-') ++q;
    if (q >= jp->end) {
        jp_error(jp, field, "expected number");
        return -1;
    }
    if (*q == '0') {
        ++q;
        if (q < jp->end && isdigit((unsigned char)*q)) {
            jp_error(jp, field, "invalid number with leading zero");
            return -1;
        }
    } else if (*q >= '1' && *q <= '9') {
        while (q < jp->end && isdigit((unsigned char)*q)) ++q;
    } else {
        jp_error(jp, field, "expected number");
        return -1;
    }
    if (q < jp->end && *q == '.') {
        ++q;
        if (q >= jp->end || !isdigit((unsigned char)*q)) {
            jp_error(jp, field, "invalid number: missing fraction digits");
            return -1;
        }
        while (q < jp->end && isdigit((unsigned char)*q)) ++q;
    }
    if (q < jp->end && (*q == 'e' || *q == 'E')) {
        ++q;
        if (q < jp->end && (*q == '+' || *q == '-')) ++q;
        if (q >= jp->end || !isdigit((unsigned char)*q)) {
            jp_error(jp, field, "invalid number: missing exponent digits");
            return -1;
        }
        while (q < jp->end && isdigit((unsigned char)*q)) ++q;
    }

    char *endptr = NULL;
    errno = 0;
    double v = strtod(start, &endptr);
    if (endptr != q) {
        jp_error(jp, field, "invalid number literal");
        return -1;
    }
    if (!isfinite(v) || v > (double)FLT_MAX || v < -(double)FLT_MAX) {
        jp_error(jp, field, "non-finite or out-of-range number");
        return -1;
    }
    jp->p = q;
    if (val) *val = v;
    return 0;
}

static int skip_value(JsonParser *jp, const char *field);

static int skip_object(JsonParser *jp, const char *field)
{
    /* 当前字符为 '{' */
    ++jp->p;
    skip_ws(jp);
    if (jp->p < jp->end && *jp->p == '}') {
        ++jp->p;
        return 0;
    }
    for (;;) {
        skip_ws(jp);
        if (jp->p >= jp->end || *jp->p != '"') {
            jp_error(jp, field, "expected object key string");
            return -1;
        }
        if (parse_string(jp, NULL, 0, field) != 0) return -1;
        if (expect_char(jp, ':', field) != 0) return -1;
        if (skip_value(jp, field) != 0) return -1;
        skip_ws(jp);
        if (jp->p >= jp->end) {
            jp_error(jp, field, "unterminated object");
            return -1;
        }
        if (*jp->p == ',') {
            ++jp->p;
            continue;
        }
        if (*jp->p == '}') {
            ++jp->p;
            return 0;
        }
        jp_error(jp, field, "expected ',' or '}' in object");
        return -1;
    }
}

static int skip_array(JsonParser *jp, const char *field)
{
    /* 当前字符为 '[' */
    ++jp->p;
    skip_ws(jp);
    if (jp->p < jp->end && *jp->p == ']') {
        ++jp->p;
        return 0;
    }
    for (;;) {
        if (skip_value(jp, field) != 0) return -1;
        skip_ws(jp);
        if (jp->p >= jp->end) {
            jp_error(jp, field, "unterminated array");
            return -1;
        }
        if (*jp->p == ',') {
            ++jp->p;
            continue;
        }
        if (*jp->p == ']') {
            ++jp->p;
            return 0;
        }
        jp_error(jp, field, "expected ',' or ']' in array");
        return -1;
    }
}

static int skip_value(JsonParser *jp, const char *field)
{
    if (++jp->depth > JSON_MAX_DEPTH) {
        jp_error(jp, field, "JSON nesting too deep");
        return -1;
    }
    skip_ws(jp);
    if (jp->p >= jp->end) {
        jp_error(jp, field, "unexpected end of input");
        return -1;
    }
    int rc = 0;
    char c = *jp->p;
    if (c == '{') {
        rc = skip_object(jp, field);
    } else if (c == '[') {
        rc = skip_array(jp, field);
    } else if (c == '"') {
        rc = parse_string(jp, NULL, 0, field);
    } else if (c == 't') {
        if (jp->end - jp->p < 4 || memcmp(jp->p, "true", 4) != 0) {
            jp_error(jp, field, "invalid literal");
            rc = -1;
        } else {
            jp->p += 4;
        }
    } else if (c == 'f') {
        if (jp->end - jp->p < 5 || memcmp(jp->p, "false", 5) != 0) {
            jp_error(jp, field, "invalid literal");
            rc = -1;
        } else {
            jp->p += 5;
        }
    } else if (c == 'n') {
        if (jp->end - jp->p < 4 || memcmp(jp->p, "null", 4) != 0) {
            jp_error(jp, field, "invalid literal");
            rc = -1;
        } else {
            jp->p += 4;
        }
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        rc = parse_number(jp, NULL, field);
    } else {
        jp_error(jp, field, "unexpected character 0x%02x",
                 (unsigned char)c);
        rc = -1;
    }
    --jp->depth;
    return rc;
}

static int parse_float_array(JsonParser *jp, const char *field, float *out,
                             size_t expected_len)
{
    skip_ws(jp);
    if (jp->p >= jp->end || *jp->p != '[') {
        jp_error(jp, field, "expected array");
        return -1;
    }
    ++jp->p;
    skip_ws(jp);
    size_t count = 0;
    if (jp->p < jp->end && *jp->p == ']') {
        ++jp->p;
        if (count != expected_len) {
            jp_error(jp, field, "expected %zu numbers, got 0", expected_len);
            return -1;
        }
        return 0;
    }
    for (;;) {
        skip_ws(jp);
        if (jp->p >= jp->end) {
            jp_error(jp, field, "unterminated array");
            return -1;
        }
        char c = *jp->p;
        if (!(c == '-' || (c >= '0' && c <= '9'))) {
            jp_error(jp, field, "expected number, got 0x%02x",
                     (unsigned char)c);
            return -1;
        }
        double v = 0.0;
        if (parse_number(jp, &v, field) != 0) return -1;
        if (count >= expected_len) {
            jp_error(jp, field,
                     "array has more than expected %zu numbers", expected_len);
            return -1;
        }
        out[count++] = (float)v;
        skip_ws(jp);
        if (jp->p >= jp->end) {
            jp_error(jp, field, "unterminated array");
            return -1;
        }
        if (*jp->p == ',') {
            ++jp->p;
            continue;
        }
        if (*jp->p == ']') {
            ++jp->p;
            break;
        }
        jp_error(jp, field, "expected ',' or ']' after number");
        return -1;
    }
    if (count != expected_len) {
        jp_error(jp, field, "expected %zu numbers, got %zu", expected_len,
                 count);
        return -1;
    }
    return 0;
}

static int parse_section(JsonParser *jp, const char *section, size_t dim,
                         float *q01, float *q99)
{
    skip_ws(jp);
    if (jp->p >= jp->end || *jp->p != '{') {
        jp_error(jp, section, "expected object");
        return -1;
    }
    ++jp->p;
    skip_ws(jp);
    int seen_q01 = 0, seen_q99 = 0;
    if (jp->p < jp->end && *jp->p == '}') {
        ++jp->p;
        jp_error(jp, section, "missing field q01/q99");
        return -1;
    }
    for (;;) {
        skip_ws(jp);
        if (jp->p >= jp->end || *jp->p != '"') {
            jp_error(jp, section, "expected field name string");
            return -1;
        }
        char key[64];
        if (parse_string(jp, key, sizeof(key), section) != 0) return -1;
        if (expect_char(jp, ':', section) != 0) return -1;

        char field[160];
        snprintf(field, sizeof(field), "%s.%s", section, key);
        if (strcmp(key, "q01") == 0) {
            if (seen_q01) {
                jp_error(jp, field, "duplicate field");
                return -1;
            }
            if (parse_float_array(jp, field, q01, dim) != 0) return -1;
            seen_q01 = 1;
        } else if (strcmp(key, "q99") == 0) {
            if (seen_q99) {
                jp_error(jp, field, "duplicate field");
                return -1;
            }
            if (parse_float_array(jp, field, q99, dim) != 0) return -1;
            seen_q99 = 1;
        } else {
            if (skip_value(jp, field) != 0) return -1;
        }

        skip_ws(jp);
        if (jp->p >= jp->end) {
            jp_error(jp, section, "unterminated object");
            return -1;
        }
        if (*jp->p == ',') {
            ++jp->p;
            continue;
        }
        if (*jp->p == '}') {
            ++jp->p;
            break;
        }
        jp_error(jp, section, "expected ',' or '}' in object");
        return -1;
    }
    if (!seen_q01) {
        jp_error(jp, section, "missing field q01");
        return -1;
    }
    if (!seen_q99) {
        jp_error(jp, section, "missing field q99");
        return -1;
    }
    return 0;
}

static char *read_all(const char *path, size_t *len_out, char *err,
                      size_t errcap)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errcap, "无法打开文件: %s", strerror(errno));
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        snprintf(err, errcap, "fseek 失败: %s", strerror(errno));
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n < 0) {
        snprintf(err, errcap, "ftell 失败: %s", strerror(errno));
        fclose(f);
        return NULL;
    }
    if (n == 0) {
        snprintf(err, errcap, "文件为空");
        fclose(f);
        return NULL;
    }
    if ((uintmax_t)n >= (uintmax_t)SIZE_MAX) {
        snprintf(err, errcap, "文件过大");
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        snprintf(err, errcap, "rewind 失败: %s", strerror(errno));
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)n + 1);
    if (!buf) {
        snprintf(err, errcap, "内存分配失败");
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    if (got != (size_t)n || ferror(f)) {
        snprintf(err, errcap, "读取失败（期望 %ld 字节，实际 %zu 字节）", n,
                 got);
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    buf[got] = '\0';
    *len_out = got;
    return buf;
}

/* allow_zero_index：仅该索引允许 q01=q99=0 的常量零通道，-1 表示不允许。
 * 官方 stats.json 只有 action[2] (gripper) 存在此特性；状态维度和其他动作
 * 维度即使值为 0 也不得放行，避免静默使用极小分母。 */
static int validate_ranges(const char *path, const char *name,
                           const float *q01, const float *q99, size_t dim,
                           int allow_zero_index)
{
    for (size_t i = 0; i < dim; ++i) {
        if (!isfinite(q01[i]) || !isfinite(q99[i])) {
            fprintf(stderr, "stats 字段非法 (%s): %s q01/q99[%zu] 不是有限数值\n",
                    path, name, i);
            return -1;
        }
        if (q99[i] < q01[i]) {
            fprintf(stderr,
                    "stats 字段非法 (%s): %s 区间反向 q99[%zu]=%.9g < "
                    "q01[%zu]=%.9g\n",
                    path, name, i, (double)q99[i], i, (double)q01[i]);
            return -1;
        }
        if (q99[i] == q01[i]) {
            const int allowed = allow_zero_index >= 0 &&
                                i == (size_t)allow_zero_index &&
                                q01[i] == 0.0f;
            if (!allowed) {
                /* 本函数同时校验 state 与 action 两个字段：报错必须写明当前
                 * 字段与维度，不能写死“仅允许 action[2] gripper=0”——否则
                 * observation.state 出现零宽度区间时，提示指向错误字段。 */
                fprintf(stderr,
                        "stats 字段非法 (%s): %s 零宽度区间 "
                        "q01[%zu]=q99[%zu]=%.9g（零宽度仅允许出现在 "
                        "action[2] gripper=0；当前是 %s[%zu]）\n",
                        path, name, i, i, (double)q01[i], name, i);
                return -1;
            }
        }
    }
    return 0;
}

int act_stats_load(const char *path, ActStats *out)
{
    if (!path || !out) {
        fprintf(stderr, "stats 参数为空\n");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    char read_err[160];
    read_err[0] = '\0';
    size_t len = 0;
    char *text = read_all(path, &len, read_err, sizeof(read_err));
    if (!text) {
        fprintf(stderr, "无法读取 stats 文件: %s (%s)\n", path, read_err);
        return -1;
    }

    JsonParser jp;
    memset(&jp, 0, sizeof(jp));
    jp.p = text;
    jp.end = text + len;
    char perr[256];
    perr[0] = '\0';
    jp.err = perr;
    jp.errcap = sizeof(perr);

    int parse_rc = -1;
    int seen_state = 0, seen_action = 0;

    skip_ws(&jp);
    if (jp.p >= jp.end || *jp.p != '{') {
        jp_error(&jp, "stats", "expected top-level JSON object");
        goto done;
    }
    ++jp.p;
    skip_ws(&jp);
    if (jp.p < jp.end && *jp.p == '}') {
        ++jp.p;
        jp_error(&jp, "stats", "missing observation.state/action");
        goto done;
    }
    for (;;) {
        skip_ws(&jp);
        if (jp.p >= jp.end || *jp.p != '"') {
            jp_error(&jp, "stats", "expected top-level key string");
            goto done;
        }
        char key[64];
        if (parse_string(&jp, key, sizeof(key), "stats") != 0) goto done;
        if (expect_char(&jp, ':', "stats") != 0) goto done;

        if (strcmp(key, ELEM_SECTION_STATE) == 0) {
            if (seen_state) {
                jp_error(&jp, ELEM_SECTION_STATE, "duplicate field");
                goto done;
            }
            if (parse_section(&jp, ELEM_SECTION_STATE, ACT_STATE_DIM,
                              out->state_q01, out->state_q99) != 0) {
                goto done;
            }
            seen_state = 1;
        } else if (strcmp(key, ELEM_SECTION_ACTION) == 0) {
            if (seen_action) {
                jp_error(&jp, ELEM_SECTION_ACTION, "duplicate field");
                goto done;
            }
            if (parse_section(&jp, ELEM_SECTION_ACTION, ACT_ACTION_DIM,
                              out->action_q01, out->action_q99) != 0) {
                goto done;
            }
            seen_action = 1;
        } else {
            char field[160];
            snprintf(field, sizeof(field), "top.%s", key);
            if (skip_value(&jp, field) != 0) goto done;
        }

        skip_ws(&jp);
        if (jp.p >= jp.end) {
            jp_error(&jp, "stats", "unterminated top-level object");
            goto done;
        }
        if (*jp.p == ',') {
            ++jp.p;
            continue;
        }
        if (*jp.p == '}') {
            ++jp.p;
            break;
        }
        jp_error(&jp, "stats", "expected ',' or '}' in top-level object");
        goto done;
    }

    skip_ws(&jp);
    if (jp.p != jp.end) {
        jp_error(&jp, "stats", "trailing data after top-level object");
        goto done;
    }
    if (!seen_state) {
        jp_error(&jp, ELEM_SECTION_STATE, "missing field");
        goto done;
    }
    if (!seen_action) {
        jp_error(&jp, ELEM_SECTION_ACTION, "missing field");
        goto done;
    }
    parse_rc = 0;

done:
    free(text);
    if (parse_rc != 0) {
        fprintf(stderr, "stats 解析失败 (%s): %s\n", path,
                perr[0] ? perr : "未知错误");
        return -1;
    }
    if (validate_ranges(path, ELEM_SECTION_STATE, out->state_q01,
                        out->state_q99, ACT_STATE_DIM, -1) != 0) {
        return -1;
    }
    /* action 维度顺序为 [left, right, gripper]，仅 gripper (index 2) 允许 0/0 */
    if (validate_ranges(path, ELEM_SECTION_ACTION, out->action_q01,
                        out->action_q99, ACT_ACTION_DIM, 2) != 0) {
        return -1;
    }
    return 0;
}
