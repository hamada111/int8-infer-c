#include "kernel.h"

void kernel_fc(const float *weight, const float *bias,
               const float *in, size_t in_size,
               float *out, size_t out_size)
{
    for (size_t o = 0; o < out_size; o++) {
        /* バイアスから始めて、掛けた結果を足していく */
        float sum = bias[o];

        for (size_t i = 0; i < in_size; i++) {
            /* o番目の出力用の重みは、in_size * oから始まる */
            sum += weight[in_size * o + i] * in[i];
        }

        out[o] = sum;
    }
}

void kernel_relu(float *buf, size_t size)
{
    for (size_t i = 0; i < size; i++) {
        if (buf[i] < 0.0f) {
            buf[i] = 0.0f;
        }
    }
}

size_t kernel_argmax(const float *buf, size_t size)
{
    size_t best = 0;    /* 今のところ一番大きい値の「添字」 */

    for (size_t i = 1; i < size; i++) {
        if (buf[i] > buf[best]) {
            best = i;
        }
    }

    return best;
}
