"""手書き数字(MNIST)のデータをダウンロードして読み込む。"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "mnist.npz"


def load_mnist():
    """(学習画像, 学習ラベル, テスト画像, テストラベル) を返す。

    画像は (枚数, 784) のuint8で、値は0〜255。ラベルは0〜9。
    """
    if not DATA_PATH.exists():
        print("データをダウンロードします")
        with urllib.request.urlopen(URL, timeout=60) as res:
            content = res.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise RuntimeError("ダウンロードしたデータが想定と違います")
        DATA_PATH.parent.mkdir(exist_ok=True)
        DATA_PATH.write_bytes(content)

    with np.load(DATA_PATH, allow_pickle=False) as d:
        return (
            d["x_train"].reshape(-1, 784),
            d["y_train"],
            d["x_test"].reshape(-1, 784),
            d["y_test"],
        )
