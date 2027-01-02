#ifndef NN_H
#define NN_H

#include <stddef.h>

/* 途中の計算結果を置く配列の大きさ。これを超えるモデルは扱えない */
#define NN_HIDDEN_MAX 64
#define NN_OUT_MAX 16

/* 全結合 → ReLU → 全結合 のモデル。重みの並びは [出力][入力] */
typedef struct {
    const float *fc1_weight;
    const float *fc1_bias;
    const float *fc2_weight;
    const float *fc2_bias;
    size_t in_size;         /* 入力の個数 */
    size_t hidden_size;     /* 隠れ層の個数 */
    size_t out_size;        /* 出力の個数 */
} NnModel;

/* 推論して、一番大きい出力の番号を返す。扱えない大きさのモデルなら-1を返す
   inには、model->in_size個の値を入れておくこと */
int nn_predict(const NnModel *model, const float *in);

#endif
