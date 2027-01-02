"""学習済みの重みを、Cのconst配列に書き出す。

使い方（リポジトリ直下で）: python tools/export_model.py
先に tools/train.py を実行しておくこと。
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "data" / "model.npz"
OUT_DIR = ROOT / "app" / "model"

NOTE = "/* tools/export_model.pyが自動生成したファイル。手で編集しない */\n"

VALUES_PER_LINE = 6     # 生成する.cの、1行に並べる個数

def to_c_order(weight):
    """重みの並びを [入力][出力] から [出力][入力] に入れ替える。"""
    return weight.T


def c_array(name, values):
    """numpyの配列を、Cのstatic const float配列の定義（文字列）にする。"""
    values = values.astype(np.float32).reshape(-1)  # 1次元に並べる
    count = len(values)
    lines = [f"static const float {name}[{count}] = {{"]
    for i in range(0, count, VALUES_PER_LINE):
        row = ", ".join(f"{v:.8e}f" for v in values[i:i + VALUES_PER_LINE])
        lines.append(f"    {row},")
    lines.append("};\n")
    return "\n".join(lines)


def make_header(n_in, n_hidden, n_out):
    return f"""{NOTE}#ifndef MNIST_MODEL_H
#define MNIST_MODEL_H

#include "nn.h"

#define MNIST_IN {n_in}
#define MNIST_HIDDEN {n_hidden}
#define MNIST_OUT {n_out}

/* 学習済みモデル。実体はmnist_model.cにある */
extern const NnModel mnist_model;

#endif
"""


def make_model():
    """4つの配列と大きさをまとめた、NnModelの実体の定義を返す。"""
    return """
const NnModel mnist_model = {
    .fc1_weight = fc1_weight,
    .fc1_bias = fc1_bias,
    .fc2_weight = fc2_weight,
    .fc2_bias = fc2_bias,
    .in_size = MNIST_IN,
    .hidden_size = MNIST_HIDDEN,
    .out_size = MNIST_OUT,
};
"""


def main():
    with np.load(MODEL_PATH, allow_pickle=False) as d:
        w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]

    n_in, n_hidden = w1.shape       # 入れ替える前は (784, 32)
    n_out = w2.shape[1]

    w1 = to_c_order(w1)
    w2 = to_c_order(w2)
    if w1.shape != (n_hidden, n_in) or w2.shape != (n_out, n_hidden):
        raise ValueError(f"重みの並びが違います: {w1.shape}, {w2.shape}")

    arrays = [
        c_array("fc1_weight", w1),
        c_array("fc1_bias", b1),
        c_array("fc2_weight", w2),
        c_array("fc2_bias", b2),
    ]
    source = NOTE + '#include "mnist_model.h"\n\n' + "\n".join(arrays)
    source += make_model()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mnist_model.h").write_text(
        make_header(n_in, n_hidden, n_out), encoding="utf-8")
    (OUT_DIR / "mnist_model.c").write_text(source, encoding="utf-8")
    print(f"{OUT_DIR.relative_to(ROOT)} に書き出しました")


if __name__ == "__main__":
    main()
