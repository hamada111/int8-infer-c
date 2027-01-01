/* tools/export_model.pyが自動生成したファイル。手で編集しない */
#ifndef MNIST_MODEL_H
#define MNIST_MODEL_H

#define MNIST_IN 784
#define MNIST_HIDDEN 32
#define MNIST_OUT 10

/* 重みの並びは [出力][入力] */
extern const float fc1_weight[MNIST_HIDDEN * MNIST_IN];
extern const float fc1_bias[MNIST_HIDDEN];
extern const float fc2_weight[MNIST_OUT * MNIST_HIDDEN];
extern const float fc2_bias[MNIST_OUT];

#endif
