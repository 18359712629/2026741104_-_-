"""全局配置：路径、随机种子与模型超参数。"""
from pathlib import Path

# 项目根目录（本文件位于 <root>/src/config.py）
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "data" / "models"

# 保证实验可复现
RANDOM_SEED = 42
TEST_SIZE = 0.2

# 参与对比的 sklearn 模型超参数
SKLEARN_MODELS = {
    "KNN": {"n_neighbors": 5},
    "SVM_RBF": {"C": 10.0, "gamma": 0.001, "probability": True},
    "RandomForest": {"n_estimators": 200, "random_state": RANDOM_SEED},
    "LogisticRegression": {"max_iter": 5000, "C": 1.0},
    "MLP": {
        "hidden_layer_sizes": (128, 64),
        "max_iter": 300,
        "alpha": 1e-4,
        "random_state": RANDOM_SEED,
    },
}

# 从零实现的 NumPy 两层神经网络超参数
SCRATCH_MLP = {
    "hidden_size": 128,
    "lr": 0.1,
    "epochs": 120,
    "batch_size": 64,
}


def ensure_dirs():
    """确保输出与模型目录存在。"""
    for d in (DATA_DIR, OUTPUT_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_chinese_font():
    """配置 matplotlib 中文字体，避免图表中文标题显示为方块。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "SimSun", "KaiTi", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False
