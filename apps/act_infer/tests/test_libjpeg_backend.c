/* libjpeg/libjpeg-turbo 解码后端：与 Pillow 输出校验及错误路径测试。 */
#include "act_preprocess.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t fnv1a64(const unsigned char *data, size_t n)
{
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static int check_frame(const char *path, uint64_t expected)
{
    int w = 0, h = 0, c = 0;
    unsigned char *data = act_load_image(path, &w, &h, &c);
    if (!data) {
        fprintf(stderr, "decode failed: %s\n", path);
        return 1;
    }
    int rc = 0;
    if (w != 320 || h != 240 || c != 3) {
        fprintf(stderr, "shape mismatch: %dx%dx%d\n", w, h, c);
        rc = 1;
    }
    const uint64_t got = fnv1a64(data, (size_t)w * h * c);
    if (got != expected) {
        fprintf(stderr, "checksum mismatch: got 0x%llx expected 0x%llx\n",
                (unsigned long long)got, (unsigned long long)expected);
        rc = 1;
    }
    act_free_image(data);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s frame_000000.jpg frame_000227.jpg\n", argv[0]);
        return 2;
    }
    int rc = 0;
    /* 与 Pillow convert('RGB') 输出一致（Pillow 12.3.0 同文件）。 */
    rc |= check_frame(argv[1], UINT64_C(0x629c90ea40aa2c3c));
    rc |= check_frame(argv[2], UINT64_C(0x1f1b4215577c763f));

    const char *bad = "/tmp/act_bad_jpeg_test.jpg";
    FILE *fp = fopen(bad, "wb");
    if (fp) {
        fputs("not a jpeg", fp);
        fclose(fp);
    }
    unsigned char *data = act_load_image(bad, NULL, NULL, NULL);
    if (data) {
        fprintf(stderr, "corrupt input unexpectedly accepted\n");
        act_free_image(data);
        rc = 1;
    }
    remove(bad);
    if (rc == 0) puts("LIBJPEG BACKEND TEST PASS");
    return rc;
}
