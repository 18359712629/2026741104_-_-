"""单样本预测：可对数据集样本或用户自制数字图片进行识别。"""
import joblib
import numpy as np
from PIL import Image

from config import DATA_DIR, MODEL_DIR


def save_model(model, name="best_model.joblib"):
    path = MODEL_DIR / name
    joblib.dump(model, path)
    print(f"  模型已保存：{path}")
    return path


def load_model(name="best_model.joblib"):
    return joblib.load(MODEL_DIR / name)


def image_to_vector(image_path):
    """将任意灰度数字图片预处理为 1x64 向量（与 digits 特征空间对齐）。

    处理步骤：转灰度 -> 缩放到 8x8 -> 反色（digits 为黑底白字）-> 归一化到 [0,1]。
    """
    img = Image.open(image_path).convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float64)
    # 若背景为白色（均值偏大），反色为黑底白字
    if arr.mean() > 127:
        arr = 255 - arr
    vec = arr.reshape(1, -1)
    vec = vec / (vec.max() + 1e-12)
    return vec


def predict_one(model, image_path=None, sample_index=None, scaler=None):
    """预测单张图片或数据集中的第 sample_index 个样本。"""
    if image_path is not None:
        vec = image_to_vector(image_path)
        if scaler is not None:
            vec = scaler.transform(vec)
    elif sample_index is not None:
        from data import load_dataset
        images, _ = load_dataset()
        vec = images[sample_index].reshape(1, -1).astype(np.float64)
        if scaler is not None:
            vec = scaler.transform(vec)
    else:
        raise ValueError("image_path 与 sample_index 至少提供一个")
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
    pred = int(model.predict(vec)[0])
    return pred, proba
