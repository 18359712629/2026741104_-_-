"""基于 scikit-learn 的多种经典机器学习分类模型。"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from config import SKLEARN_MODELS


def build_sklearn_models():
    """按配置构建模型字典。"""
    p = SKLEARN_MODELS
    return {
        "KNN": KNeighborsClassifier(**p["KNN"]),
        "SVM_RBF": SVC(**p["SVM_RBF"]),
        "RandomForest": RandomForestClassifier(**p["RandomForest"]),
        "LogisticRegression": LogisticRegression(**p["LogisticRegression"]),
        "MLP": MLPClassifier(**p["MLP"]),
    }


def train_and_predict(models, X_train, y_train, X_test):
    """逐一训练模型并返回 {模型名: 测试集预测结果}。"""
    results = {}
    for name, model in models.items():
        print(f"  [训练] {name} ...", flush=True)
        model.fit(X_train, y_train)
        results[name] = model.predict(X_test)
    return results
