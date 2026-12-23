"""从零用 NumPy 实现一个两层全连接神经网络（含反向传播）。

用于《人工智能导论》课程设计教学演示：不依赖深度学习框架，
帮助理解前向传播、Softmax、交叉熵损失与梯度下降的完整过程。
"""
import numpy as np

from config import SCRATCH_MLP, RANDOM_SEED


def softmax(z):
    """数值稳定的 Softmax。"""
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class TwoLayerMLP:
    """输入层 -> 隐藏层(ReLU) -> 输出层(Softmax)。"""

    def __init__(self, input_size, output_size=10, hidden_size=128, lr=0.1, seed=RANDOM_SEED):
        rng = np.random.default_rng(seed)
        # He 初始化，配合 ReLU 缓解梯度消失（标准差 sqrt(2 / fan_in)）
        self.W1 = rng.normal(0, np.sqrt(2.0 / input_size), (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_size), (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))
        self.lr = lr
        self.loss_history = []

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)          # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        self.proba = softmax(self.z2)             # 输出各类别概率
        return self.proba

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def fit(self, X, y, epochs=120, batch_size=64, verbose=True):
        """使用小批量梯度下降 + 交叉熵损失训练。"""
        n = X.shape[0]
        y_onehot = np.eye(10)[y]
        for epoch in range(epochs):
            perm = np.random.default_rng(RANDOM_SEED + epoch).permutation(n)
            X_shuf, y_shuf = X[perm], y_onehot[perm]
            for start in range(0, n, batch_size):
                xb = X_shuf[start:start + batch_size]
                yb = y_shuf[start:start + batch_size]
                m = xb.shape[0]

                # 前向
                proba = self.forward(xb)
                # 交叉熵损失
                loss = -np.sum(yb * np.log(proba + 1e-12)) / m
                self.loss_history.append(loss)

                # 反向传播
                dz2 = (proba - yb) / m
                dW2 = self.a1.T @ dz2
                db2 = np.sum(dz2, axis=0, keepdims=True)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (self.z1 > 0)           # ReLU 导数
                dW1 = xb.T @ dz1
                db1 = np.sum(dz1, axis=0, keepdims=True)

                # 参数更新
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1

            if verbose and (epoch + 1) % 20 == 0:
                print(f"    epoch {epoch + 1:3d}/{epochs}  loss={loss:.4f}", flush=True)
        return self


def build_scratch_model(input_size):
    """按配置构建从零实现的神经网络。"""
    cfg = SCRATCH_MLP
    return TwoLayerMLP(input_size=input_size, hidden_size=cfg["hidden_size"], lr=cfg["lr"]), cfg
