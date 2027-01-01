#ifndef KERNEL_H
#define KERNEL_H

#include <stddef.h>

/* 全結合：out[o] = Σ(weight[o][i] × in[i]) + bias[o]
   weightは [出力][入力] の順に、1次元で並べたもの */
void kernel_fc(const float *weight, const float *bias,
               const float *in, size_t in_size,
               float *out, size_t out_size);

/* ReLU：負の値を0にする。bufを直接書き換える */
void kernel_relu(float *buf, size_t size);

/* 一番大きい値の添字を返す。同じ値が複数あれば、先にあるほうを返す
   sizeは1以上であること */
size_t kernel_argmax(const float *buf, size_t size);

#endif
