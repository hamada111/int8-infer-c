/* 学習したモデルで、Cの予測がPythonと一致するかを調べる */
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

#include "check.h"
#include "mnist_model.h"
#include "mnist_samples.h"

/* 0〜255の画素を、0.0〜1.0の小数にする（学習のときと同じ変換） */
static void normalize(const uint8_t *pixels, float *out, size_t size)
{
    for (size_t i = 0; i < size; i++) {
        out[i] = pixels[i] / 255.0f;
    }
}

static void test_mnist(void)
{
    float in[MNIST_IN];

    for (size_t n = 0; n < SAMPLE_COUNT; n++) {
        const uint8_t *image = &sample_images[SAMPLE_PIXELS * n];

        normalize(image, in, MNIST_IN);

        CHECK(nn_predict(&mnist_model, in) == sample_expected[n]);
    }
}

int main(void)
{
    CHECK(SAMPLE_PIXELS == MNIST_IN);
    test_mnist();

    printf("%d件中 %d件 失敗\n", total, failed);

    /* 失敗が0件なら0、1件でもあれば1を返す */
    return failed == 0 ? 0 : 1;
}
