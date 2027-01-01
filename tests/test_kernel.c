#include <stdio.h>

#include "kernel.h"

static int total = 0;       /* 調べた件数 */
static int failed = 0;      /* 失敗した件数 */

/* condが正しければOK。違えば、ファイル名、行番号、式を表示する */
#define CHECK(cond)                                             \
    do {                                                        \
        total++;                                                \
        if (!(cond)) {                                          \
            failed++;                                           \
            printf("NG: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                       \
    } while (0)

static void test_kernel_fc(void)
{
    /* 入力3個、出力2個。floatで誤差なく表せる値だけを使う */
    const float weight[2 * 3] = {
        1.0f, 2.0f, 3.0f,       /* 出力0用 */
        4.0f, 5.0f, 6.0f,       /* 出力1用 */
    };
    const float bias[2] = { 0.5f, -1.0f };
    const float in[3] = { 1.0f, 2.0f, 3.0f };
    float out[3] = { 0.0f, 0.0f, 99.0f };   /* out[2]は、はみ出しの検査用 */

    kernel_fc(weight, bias, in, 3, out, 2);

    CHECK(out[0] == 14.5f);     /* 1*1 + 2*2 + 3*3 + 0.5 */
    CHECK(out[1] == 31.0f);     /* 4*1 + 5*2 + 6*3 - 1.0 */
    CHECK(out[2] == 99.0f);     /* 範囲外に書き込んでいない */
}

/* 入力の個数を変えても、正しい重みを読めるか */
static void test_kernel_fc_other_size(void)
{
    /* 入力2個、出力3個 */
    const float weight[3 * 2] = {
        1.0f, 2.0f,             /* 出力0用 */
        3.0f, 4.0f,             /* 出力1用 */
        5.0f, 6.0f,             /* 出力2用 */
    };
    const float bias[3] = { 0.0f, 0.5f, -1.0f };
    const float in[2] = { 1.0f, 2.0f };
    float out[3] = { 0.0f, 0.0f, 0.0f };

    kernel_fc(weight, bias, in, 2, out, 3);

    CHECK(out[0] == 5.0f);      /* 1*1 + 2*2 + 0.0 */
    CHECK(out[1] == 11.5f);     /* 3*1 + 4*2 + 0.5 */
    CHECK(out[2] == 16.0f);     /* 5*1 + 6*2 - 1.0 */
}

static void test_kernel_relu(void)
{
    float buf[5] = { -1.5f, 0.0f, 2.5f, -0.25f, -99.0f };

    kernel_relu(buf, 4);

    CHECK(buf[0] == 0.0f);      /* 負の値は0になる */
    CHECK(buf[1] == 0.0f);
    CHECK(buf[2] == 2.5f);      /* 正の値はそのまま */
    CHECK(buf[3] == 0.0f);
    CHECK(buf[4] == -99.0f);    /* 範囲外に書き込んでいない */
}

static void test_kernel_argmax(void)
{
    const float first[3] = { 9.0f, 1.0f, 2.0f };
    const float middle[4] = { 1.0f, 3.0f, 8.0f, 5.0f };
    const float last[3] = { 1.0f, 2.0f, 9.0f };
    const float negative[3] = { -5.0f, -1.0f, -3.0f };
    const float same[3] = { 1.0f, 7.0f, 7.0f };

    CHECK(kernel_argmax(first, 3) == 0);
    CHECK(kernel_argmax(middle, 4) == 2);
    CHECK(kernel_argmax(last, 3) == 2);
    CHECK(kernel_argmax(negative, 3) == 1);     /* 全部が負でも選べる */
    CHECK(kernel_argmax(same, 3) == 1);         /* 同じ値なら先のほう */
    CHECK(kernel_argmax(first, 1) == 0);        /* 1個だけでも動く */
}

int main(void)
{
    test_kernel_fc();
    test_kernel_fc_other_size();
    test_kernel_relu();
    test_kernel_argmax();

    printf("%d件中 %d件 失敗\n", total, failed);

    /* 失敗が0件なら0、1件でもあれば1を返す */
    return failed == 0 ? 0 : 1;
}
