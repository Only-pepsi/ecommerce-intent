# -*- coding: utf-8 -*-
"""电商用户购买预测 - 模型训练：MySQL -> 预处理 -> 逻辑回归 -> 评估 & 保存 model_lr.pkl。"""
import os
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model_common import FEATURE_COLS, load_model_features, prepare_features

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_lr.pkl')
PREDICT_THRESHOLD = 0.50  # 预测阈值（默认阈值，与评估/预测脚本统一口径）


def train_model(df):
    """训练逻辑回归并打印评估指标、特征权重，返回 (model, scaler, feature_cols)。"""
    X, y = df[FEATURE_COLS], df['label']
    print('[INFO] 特征维度: {}\n[INFO] 标签分布:\n{}'.format(X.shape, y.value_counts()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print('[INFO] 训练集: {} 条, 测试集: {} 条'.format(len(X_train), len(X_test)))

    model = LogisticRegression(
        C=100, class_weight='balanced', solver='liblinear', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    print('[OK] 模型训练完成')

    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= PREDICT_THRESHOLD).astype(int)
    print('\n' + '=' * 50 + '\n  模型评估报告（阈值 = {}）\n'.format(PREDICT_THRESHOLD) + '=' * 50)
    print('准确率 (Accuracy):  {:.4f}'.format(accuracy_score(y_test, y_pred)))
    print('精确率 (Precision): {:.4f}'.format(precision_score(y_test, y_pred)))
    print('召回率 (Recall):    {:.4f}'.format(recall_score(y_test, y_pred)))
    print('F1 分数 (F1):       {:.4f}'.format(f1_score(y_test, y_pred)))
    print('AUC:                {:.4f}'.format(roc_auc_score(y_test, y_prob)))
    print('\n混淆矩阵:\n{}'.format(confusion_matrix(y_test, y_pred)))
    print('\n分类报告:\n{}'.format(classification_report(y_test, y_pred, target_names=['不购买', '购买'])))

    print('\n特征权重 (Top 10):')
    coef_df = pd.DataFrame({'feature': FEATURE_COLS, 'weight': model.coef_[0]})
    for _, row in coef_df.sort_values('weight', ascending=False).head(10).iterrows():
        print('  {:20s} : {:.4f}'.format(row['feature'], row['weight']))
    return model, scaler, FEATURE_COLS


def main():
    print('=' * 60 + '\n  电商用户购买预测 - 模型训练\n' + '=' * 60)
    df, encoders = prepare_features(load_model_features())
    print('[OK] 数据预处理完成: {} 行'.format(df.shape[0]))
    model, scaler, feature_cols = train_model(df)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler, 'feature_cols': feature_cols, 'encoders': encoders}, f)
    print('[OK] 模型已保存到: {}\n'.format(MODEL_PATH) + '=' * 60 + '\n  模型训练流程完成！\n' + '=' * 60)


if __name__ == '__main__':
    main()
