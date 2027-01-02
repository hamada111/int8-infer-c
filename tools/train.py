"""手書き数字を学習し、小数版の正解率を測る。

使い方（リポジトリ直下で）: python tools/train.py
"""

import os
from pathlib import Path

# 小さい行列の計算は、スレッドを分けないほうが速い（numpyより先に設定する）
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.neural_network import MLPClassifier

from mnist import load_mnist

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "model.npz"


def normalize(x):
    """0〜255の画素の値を、0.0〜1.0の小数にする。"""
    return x / 255


def main():
    x_train, y_train, x_test, y_test = load_mnist()
    x_train = normalize(x_train)
    x_test = normalize(x_test)

    model = MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        max_iter=20,        # 学習データを最大で何周するか
        random_state=0,     # 乱数を固定し、毎回同じ結果にする
        verbose=True,       # 1周ごとに損失を表示する
    )

    model.fit(x_train, y_train)

    pred = model.predict(x_test)
    accuracy = np.mean(pred == y_test)

    print(f"テストの正解率: {accuracy * 100:.2f}%")

    # 重みと、テスト画像の予測を保存する（export_*.pyで使う）
    np.savez(
        MODEL_PATH,
        w1=model.coefs_[0], b1=model.intercepts_[0],
        w2=model.coefs_[1], b2=model.intercepts_[1],
        pred=pred,
    )


if __name__ == "__main__":
    main()
