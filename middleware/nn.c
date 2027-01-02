#include "nn.h"
#include "kernel.h"

int nn_predict(const NnModel *model, const float *in)
{
    float hidden[NN_HIDDEN_MAX];    /* 隠れ層の値 */
    float out[NN_OUT_MAX];          /* 出力層の値 */

    /* 配列に入りきらないモデルは、計算する前に断る */
    if (model->hidden_size > NN_HIDDEN_MAX || model->out_size > NN_OUT_MAX) {
        return -1;
    }

    kernel_fc(model->fc1_weight, model->fc1_bias,
              in, model->in_size,
              hidden, model->hidden_size);

    kernel_relu(hidden, model->hidden_size);

    kernel_fc(model->fc2_weight, model->fc2_bias,
              hidden, model->hidden_size,
              out, model->out_size);

    return (int)kernel_argmax(out, model->out_size);
}
