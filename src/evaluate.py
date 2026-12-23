"""模型评估与结果可视化：准确率、分类报告、混淆矩阵、对比柱状图。"""
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import OUTPUT_DIR


def evaluate_all(y_test, preds):
    """计算各模型准确率并返回汇总字典。"""
    summary = {}
    for name, y_pred in preds.items():
        acc = accuracy_score(y_test, y_pred)
        summary[name] = acc
        print(f"  {name:<22} 准确率 = {acc:.4f}")
    return summary


def print_best_report(y_test, preds, summary):
    """打印最佳模型的分类报告与混淆矩阵。"""
    best_name = max(summary, key=summary.get)
    print(f"\n  最佳模型：{best_name}（准确率 {summary[best_name]:.4f}）")
    print("\n  分类报告：")
    print(classification_report(y_test, preds[best_name], digits=4))
    cm = confusion_matrix(y_test, preds[best_name])
    print("  混淆矩阵：")
    print(cm)
    return best_name, cm


def save_charts(summary, best_name, cm, y_test, best_pred, images=None, labels=None):
    """保存模型对比图与最佳模型混淆矩阵热力图。"""
    from config import setup_chinese_font
    setup_chinese_font()
    import matplotlib.pyplot as plt

    # 1) 各模型准确率对比柱状图
    names = list(summary.keys())
    accs = [summary[n] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, accs, color="#4C78A8")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("手写数字识别：多模型准确率对比")
    ax.bar_label(bars, fmt="%.4f", padding=3)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=130)
    plt.close(fig)

    # 2) 最佳模型混淆矩阵热力图
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"混淆矩阵（{best_name}）")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # 3) 错误样本示例（若提供原始图像）
    if images is not None and labels is not None:
        wrong = np.where(best_pred != y_test)[0][:12]
        if len(wrong) > 0:
            cols = 4
            rows = int(np.ceil(len(wrong) / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(8, 2 * rows))
            axes = np.atleast_1d(axes).ravel()
            for ax, idx in zip(axes, wrong):
                ax.imshow(images[idx], cmap="gray")
                ax.set_title(f"真={y_test[idx]} 预={best_pred[idx]}", fontsize=8)
                ax.axis("off")
            for ax in axes[len(wrong):]:
                ax.axis("off")
            fig.suptitle(f"{best_name} 部分误判样本")
            fig.tight_layout()
            fig.savefig(OUTPUT_DIR / "error_samples.png", dpi=130)
            plt.close(fig)
