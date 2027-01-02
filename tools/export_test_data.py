"""テスト画像の一部と、それに対するPythonの予測を、Cの配列に書き出す。

使い方（リポジトリ直下で）: python tools/export_test_data.py
先に tools/train.py を実行しておくこと。
"""

from pathlib import Path

import numpy as np

from mnist import load_mnist

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "data" / "model.npz"
OUT_PATH = ROOT / "tests" / "mnist_samples.h"

SAMPLE_COUNT = 100      # 書き出す画像の枚数
VALUES_PER_LINE = 16    # 生成する.hの、1行に並べる個数


def c_values(values):
    """数値を「1, 2, 3,」の形に並べた文字列にする。"""
    lines = []
    for i in range(0, len(values), VALUES_PER_LINE):
        row = ", ".join(str(v) for v in values[i:i + VALUES_PER_LINE])
        lines.append(f"    {row},")
    return "\n".join(lines)


def main():
    _, _, x_test, _ = load_mnist()      # 画素は0〜255の整数のまま使う
    with np.load(MODEL_PATH, allow_pickle=False) as d:
        pred = d["pred"]                # テスト画像1万枚分の、Pythonの予測

    images = x_test[:SAMPLE_COUNT]
    expected = pred[:SAMPLE_COUNT]

    OUT_PATH.write_text(f"""\
/* tools/export_test_data.pyが自動生成したファイル。手で編集しない */
#ifndef MNIST_SAMPLES_H
#define MNIST_SAMPLES_H

#include <stdint.h>

#define SAMPLE_COUNT {len(images)}
#define SAMPLE_PIXELS {images.shape[1]}

/* 画像。1枚ずつ順に並べたもの（0〜255） */
static const uint8_t sample_images[SAMPLE_COUNT * SAMPLE_PIXELS] = {{
{c_values(images.reshape(-1))}
}};

/* Pythonの予測（画像の正解ではない） */
static const uint8_t sample_expected[SAMPLE_COUNT] = {{
{c_values(expected)}
}};

#endif
""", encoding="utf-8")
    print(f"{OUT_PATH.relative_to(ROOT)} に書き出しました")


if __name__ == "__main__":
    main()
