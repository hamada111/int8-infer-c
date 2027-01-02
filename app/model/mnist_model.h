/* tools/export_model.pyが自動生成したファイル。手で編集しない */
#ifndef MNIST_MODEL_H
#define MNIST_MODEL_H

#include "nn.h"

#define MNIST_IN 784
#define MNIST_HIDDEN 32
#define MNIST_OUT 10

/* 学習済みモデル。実体はmnist_model.cにある */
extern const NnModel mnist_model;

#endif
