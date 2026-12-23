"""数据加载、探索与预处理。

默认使用 sklearn 内置的 digits 数据集（1797 张 8x8 灰度手写数字图像，10 个类别），
无需联网下载，保证在项目评阅期间可离线复现。
同时支持读取用户自制的 8x8 或任意尺寸灰度数字图片进行预测。
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from config import RANDOM_SEED, TEST_SIZE


def load_dataset():
    """加载 digits 数据集，返回 (images, labels)。

    images: shape (1797, 8, 8)，像素值 0~16
    labels: shape (1797,)，类别 0~9
    """
    digits = load_digits()
    return digits.images, digits.target


def preprocess(images, labels):
    """展平、归一化并划分训练集/测试集。

    返回 X_train, X_test, y_train, y_test, scaler
    """
    # 将 8x8 图像展平为 64 维向量
    X = images.reshape(len(images), -1).astype(np.float64)
    # 归一化到 [0, 1]，消除量纲影响、加快梯度下降收敛
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)
    # 分层抽样：保证训练/测试集中各类别比例一致
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=labels
    )
    return X_train, X_test, y_train, y_test, scaler


def save_sample_gallery(images, labels, out_path, n_per_class=5):
    """保存每类若干样本的可视化拼图（需 matplotlib）。"""
    from config import setup_chinese_font
    setup_chinese_font()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(10, n_per_class, figsize=(n_per_class * 1.2, 12))
    for digit in range(10):
        idxs = np.where(labels == digit)[0][:n_per_class]
        for col, idx in enumerate(idxs):
            ax = axes[digit, col]
            ax.imshow(images[idx], cmap="gray", interpolation="nearest")
            ax.axis("off")
            if col == 0:
                ax.set_title(f"label={digit}", fontsize=8)
    fig.suptitle("Digits 数据集各类别样本示例", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
