"""手写数字识别系统 - 命令行主入口。

用法：
    python src/main.py              # 交互菜单
    python src/main.py --all        # 一键运行：训练全部模型 + 评估 + 保存图表与最佳模型
    python src/main.py --predict 5  # 预测 digits 数据集中第 5 个样本
    python src/main.py --image my.png  # 预测自制数字图片
"""
import argparse
import sys
import warnings
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)

from config import ensure_dirs, OUTPUT_DIR, MODEL_DIR
from data import load_dataset, preprocess, save_sample_gallery
from models import build_sklearn_models, train_and_predict
from nn_from_scratch import build_scratch_model
from evaluate import evaluate_all, print_best_report, save_charts
from predict import save_model, predict_one


def run_full_pipeline():
    """完整流程：加载 -> 预处理 -> 训练多模型 -> 评估 -> 可视化 -> 保存最佳模型。"""
    ensure_dirs()
    print("=" * 60)
    print(" 基于机器学习的手写数字识别系统")
    print("=" * 60)

    print("\n[1/5] 加载并预处理数据 ...")
    images, labels = load_dataset()
    X_train, X_test, y_train, y_test, scaler = preprocess(images, labels)
    print(f"  样本总数={len(labels)}，特征维度={X_train.shape[1]}，"
          f"训练集={len(y_train)}，测试集={len(y_test)}")
    save_sample_gallery(images, labels, OUTPUT_DIR / "sample_gallery.png")

    print("\n[2/5] 训练 scikit-learn 对比模型 ...")
    models = build_sklearn_models()
    preds = train_and_predict(models, X_train, y_train, X_test)

    print("\n[3/5] 从零实现的两层神经网络（NumPy 反向传播）...")
    scratch, cfg = build_scratch_model(X_train.shape[1])
    scratch.fit(X_train, y_train, epochs=cfg["epochs"], batch_size=cfg["batch_size"])
    preds["Scratch_MLP"] = scratch.predict(X_test)

    print("\n[4/5] 模型评估与对比 ...")
    summary = evaluate_all(y_test, preds)
    best_name, cm = print_best_report(y_test, preds, summary)

    # 保存最佳 sklearn 模型与归一化器（便于后续单样本预测）
    if best_name in models:
        save_model(models[best_name], "best_model.joblib")
    else:
        # 若从零实现的神经网络最佳，则回退保存准确率最高的 sklearn 模型
        sk_best = max((k for k in models), key=lambda k: summary[k])
        save_model(models[sk_best], "best_model.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    print("\n[5/5] 保存可视化图表 ...")
    save_charts(summary, best_name, cm, y_test, preds[best_name], images, labels)
    print(f"  图表输出目录：{OUTPUT_DIR}")
    print("\n完成！")


def interactive_menu():
    """交互式菜单。"""
    while True:
        print("\n====== 手写数字识别系统 ======")
        print("1. 一键训练全部模型并评估")
        print("2. 预测数据集中的指定样本")
        print("3. 预测自制数字图片")
        print("0. 退出")
        choice = input("请选择：").strip()
        if choice == "1":
            run_full_pipeline()
        elif choice == "2":
            try:
                idx = int(input("输入样本序号 (0~1796)：").strip())
                _, labels = load_dataset()
                pred, proba = predict_one(load_model_or_exit(), sample_index=idx, scaler=joblib_load_scaler())
                print(f"  样本 {idx}：真实标签={labels[idx]}，预测结果={pred}")
                if proba is not None:
                    print(f"  置信度：{proba[pred]:.4f}")
            except (ValueError, FileNotFoundError) as e:
                print(f"  输入有误或模型未训练：{e}")
        elif choice == "3":
            path = input("输入图片路径：").strip().strip('"')
            try:
                from predict import load_model
                model = load_model()
                scaler = joblib_load_scaler()
                pred, proba = predict_one(model, image_path=path, scaler=scaler)
                print(f"  图片识别结果：{pred}")
                if proba is not None:
                    print(f"  置信度：{proba[pred]:.4f}")
            except (FileNotFoundError, OSError) as e:
                print(f"  图片读取失败：{e}")
        elif choice == "0":
            print("再见！")
            break
        else:
            print("  无效选择，请重新输入。")


def joblib_load_scaler():
    import joblib
    from config import MODEL_DIR
    return joblib.load(MODEL_DIR / "scaler.joblib")


def main():
    parser = argparse.ArgumentParser(description="手写数字识别系统")
    parser.add_argument("--all", action="store_true", help="一键运行完整流程")
    parser.add_argument("--predict", type=int, help="预测数据集第 N 个样本")
    parser.add_argument("--image", type=str, help="预测自制数字图片路径")
    args = parser.parse_args()

    if args.all:
        run_full_pipeline()
    elif args.predict is not None:
        _, labels = load_dataset()
        pred, proba = predict_one(load_model_or_exit(), sample_index=args.predict, scaler=joblib_load_scaler())
        print(f"样本 {args.predict}：真实标签={labels[args.predict]}，预测结果={pred}"
              + (f"，置信度={proba[pred]:.4f}" if proba is not None else ""))
    elif args.image:
        pred, proba = predict_one(load_model_or_exit(), image_path=args.image, scaler=joblib_load_scaler())
        print(f"图片识别结果：{pred}" + (f"，置信度={proba[pred]:.4f}" if proba is not None else ""))
    else:
        interactive_menu()


def load_model_or_exit():
    from predict import load_model
    try:
        return load_model()
    except FileNotFoundError:
        print("尚未训练模型，请先运行：python src/main.py --all")
        sys.exit(1)


if __name__ == "__main__":
    main()
