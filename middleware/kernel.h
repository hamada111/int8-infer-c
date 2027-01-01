#ifndef KERNEL_H
#define KERNEL_H

#include <stddef.h>

/* 全結合：out[o] = Σ(weight[o][i] × in[i]) + bias[o]
   weightは [出力][入力] の順に、1次元で並べたもの */
void kernel_fc(const float *weight, const float *bias,
               const float *in, size_t in_size,
               float *out, size_t out_size);

#endif
