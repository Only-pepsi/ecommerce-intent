# -*- coding: utf-8 -*-
"""电商用户购买预测 - 模型预测：加载 model_lr.pkl，对全量用户打分并输出高意向名单。"""
import os
import pickle

import numpy as np
import pandas as pd

from model_common import CAT_COLS, COL_RENAME, FILL_COLS, load_model_features

PREDICT_THRESHOLD = 0.50  # 概率 >= 该值判定为高购买意向（默认阈值，与评估/训练脚本统一）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_lr.pkl')
OUTPUT_PATH = os.path.join(BASE_DIR, 'model_test_all_user_result.csv')


def load_model():
    if not os.path.exists(MODEL_PATH):
        print('[ERROR] 模型文件不存在: {}\n  请先运行 train_model.py 训练模型'.format(MODEL_PATH))
        return None
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    model, scaler, feature_cols = data['model'], data['scaler'], data['feature_cols']
    encoders = data.get('encoders', {})
    print('[OK] 模型加载完成\n  特征列 ({} 个): {}'.format(len(feature_cols), feature_cols))
    return model, scaler, feature_cols, encoders


def predict(model, scaler, feature_cols, encoders, df):
    """对全量用户打分，按购买意向概率降序返回结果 DataFrame。"""
    user_ids = df['user_id'].values
    df = df.rename(columns=COL_RENAME)
    X = df[feature_cols].copy()
    for c in FILL_COLS:
        if c in X.columns:
            X[c] = X[c].fillna(0)
    # 用训练时保存的 encoders 做 transform，避免重新 fit 导致映射不一致
    for c in CAT_COLS:
        if c in X.columns and c in encoders:
            X[c] = encoders[c].transform(X[c].astype(str))
    X = X[feature_cols]
    y_prob = model.predict_proba(scaler.transform(X))[:, 1]
    result_df = pd.DataFrame({
        'user_id': user_ids,
        'age': df['age'].values,
        'gender': df['gender'].values,
        'province': df['province'].values,
        'city': df['city'].values,
        'purchase_intent_prob': np.round(y_prob, 4),
        'is_high_purchase_intent': (y_prob >= PREDICT_THRESHOLD).astype(int),
        'label': df['label'].values if 'label' in df.columns else '',
    })
    return result_df.sort_values('purchase_intent_prob', ascending=False).reset_index(drop=True)


def output_results(result_df):
    print('\n' + '=' * 60 + '\n     模型预测结果：TOP 30 高采购意向用户\n' + '=' * 60)
    print(result_df.head(30).to_string(index=False))
    total = len(result_df)
    high_intent = result_df['is_high_purchase_intent'].sum()
    print('\n' + '-' * 40)
    print('总用户数:           {}'.format(total))
    print('高购买意向用户数:    {} ({:.2f}%)'.format(high_intent, high_intent / total * 100))
    print('非高购买意向用户数:  {} ({:.2f}%)'.format(total - high_intent, (total - high_intent) / total * 100))
    result_df.to_csv(OUTPUT_PATH, index=False)
    print('\n[OK] 预测结果已保存到: {}'.format(OUTPUT_PATH))
    return OUTPUT_PATH


def main():
    print('=' * 60 + '\n  电商用户购买预测 - 模型预测\n' + '=' * 60)
    result = load_model()
    if result is None:
        return
    model, scaler, feature_cols, encoders = result
    df = load_model_features()
    print('\n【第三步】预测购买意向（阈值={}）'.format(PREDICT_THRESHOLD))
    result_df = predict(model, scaler, feature_cols, encoders, df)
    output_results(result_df)
    print('\n' + '=' * 60 + '\n  模型预测流程完成！\n' + '=' * 60)


if __name__ == '__main__':
    main()
