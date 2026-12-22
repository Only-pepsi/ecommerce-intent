# -*- coding: utf-8 -*-
"""电商用户购买预测 - 模型评估：加载 model_lr.pkl -> 指标计算 -> 图表与 CSV 输出。"""
import os
import pickle

import matplotlib
matplotlib.use('Agg')  # 无图形界面，使用非交互后端
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split

from model_common import load_model_features, prepare_features

plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_lr.pkl')
METRICS_CSV = os.path.join(BASE_DIR, 'model_evaluation_metrics.csv')
CHART_PATH = os.path.join(BASE_DIR, 'model_evaluation_charts.png')
PREDICT_THRESHOLD = 0.50


def load_model():
    if not os.path.exists(MODEL_PATH):
        print('[ERROR] 模型文件不存在: {}\n  请先运行 train_model.py 训练模型'.format(MODEL_PATH))
        return None
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    print('[OK] 模型加载完成')
    return data['model'], data['scaler'], data['feature_cols'], data.get('encoders', {})


def evaluate(model, scaler, feature_cols, X_train, X_test, y_train, y_test):
    """按阈值评估模型，打印指标与图表路径，保存指标 CSV 和三联图。"""
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= PREDICT_THRESHOLD).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print('\n' + '=' * 60 + '\n  模型评估报告（阈值 = {}）\n'.format(PREDICT_THRESHOLD) + '=' * 60)
    print('Accuracy:  {:.4f}\nPrecision: {:.4f}\nRecall:    {:.4f}\nF1:        {:.4f}\nAUC:       {:.4f}'.format(
        accuracy, precision, recall, f1, auc))
    print('\n分类报告:\n{}'.format(classification_report(
        y_test, y_pred, digits=4, target_names=['无意向', '有意向'])))
    print('混淆矩阵:\n{}'.format(cm))

    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1')
    print('交叉验证 F1 (5折): {:.4f} (+/- {:.4f})'.format(cv_scores.mean(), cv_scores.std()))

    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'CV_F1_mean'],
        'Score': [accuracy, precision, recall, f1, auc, cv_scores.mean()],
    })
    metrics_df.to_csv(METRICS_CSV, index=False)
    print('\n[OK] 评估指标已保存至: {}'.format(METRICS_CSV))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, label='AUC = {:.4f}'.format(auc), lw=2)
    axes[0].plot([0, 1], [0, 1], 'k--')
    axes[0].set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC Curve')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Non-intent', 'High-intent'], yticklabels=['Non-intent', 'High-intent'])
    axes[1].set(xlabel='Predicted', ylabel='Actual', title='Confusion Matrix')

    prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_prob)
    axes[2].plot(rec_vals, prec_vals, lw=2, color='green')
    axes[2].set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curve')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print('[OK] 评估图表已保存至: {}'.format(CHART_PATH))
    return metrics_df


def main():
    print('=' * 60 + '\n  电商用户购买预测 - 模型评估\n' + '=' * 60)
    result = load_model()
    if result is None:
        return
    model, scaler, feature_cols, encoders = result
    df, _ = prepare_features(load_model_features(), encoders)
    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], df['label'], test_size=0.3, random_state=42, stratify=df['label'])
    print('[OK] 数据预处理完成，训练集: {}, 测试集: {}'.format(len(X_train), len(X_test)))
    evaluate(model, scaler, feature_cols, X_train, X_test, y_train, y_test)
    print('\n' + '=' * 60 + '\n  模型评估流程完成！\n' + '=' * 60)
    print('\n产出文件：\n  1. {} (评估指标)\n  2. {} (ROC + 混淆矩阵 + PR曲线)'.format(METRICS_CSV, CHART_PATH))


if __name__ == '__main__':
    main()
