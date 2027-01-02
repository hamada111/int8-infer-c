#include <stdio.h>

#include "check.h"
#include "nn.h"

/* 手で計算できる小さなモデル（入力2 → 隠れ層3 → 出力4）
   隠れ層：h0 = x0 - x1,  h1 = x1 - x0,  h2 = x0 + x1 - 10  （このあとReLU）
   出力  ：y0 = h0,  y1 = h1,  y2 = h2,  y3 = 3 - h0 - h1 */
static const float fc1_weight[3 * 2] = {
    1.0f, -1.0f,
    -1.0f, 1.0f,
    1.0f, 1.0f,
};
static const float fc1_bias[3] = { 0.0f, 0.0f, -10.0f };
static const float fc2_weight[4 * 3] = {
    1.0f, 0.0f, 0.0f,
    0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 1.0f,
    -1.0f, -1.0f, 0.0f,
};
static const float fc2_bias[4] = { 0.0f, 0.0f, 0.0f, 3.0f };

static const NnModel small_model = {
    fc1_weight, fc1_bias, fc2_weight, fc2_bias, 2, 3, 4
};

static void test_nn_predict(void)
{
    const float in0[2] = { 2.0f, 0.0f };    /* y = { 2, 0, 0, 1 } */
    const float in1[2] = { 0.0f, 2.0f };    /* y = { 0, 2, 0, 1 } */
    const float in2[2] = { 10.0f, 9.0f };   /* y = { 1, 0, 9, 2 } */
    const float in3[2] = { 1.0f, 1.0f };    /* y = { 0, 0, 0, 3 } */

    CHECK(nn_predict(&small_model, in0) == 0);
    CHECK(nn_predict(&small_model, in1) == 1);
    CHECK(nn_predict(&small_model, in2) == 2);
    CHECK(nn_predict(&small_model, in3) == 3);
}

static void test_nn_predict_too_large(void)
{
    const float in[2] = { 0.0f, 0.0f };
    NnModel model = small_model;

    model.hidden_size = NN_HIDDEN_MAX + 1;
    CHECK(nn_predict(&model, in) == -1);

    model = small_model;
    model.out_size = NN_OUT_MAX + 1;
    CHECK(nn_predict(&model, in) == -1);
}

int main(void)
{
    test_nn_predict();
    test_nn_predict_too_large();

    printf("%d件中 %d件 失敗\n", total, failed);

    /* 失敗が0件なら0、1件でもあれば1を返す */
    return failed == 0 ? 0 : 1;
}
