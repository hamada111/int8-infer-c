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
