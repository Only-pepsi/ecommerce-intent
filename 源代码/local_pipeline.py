# -*- coding: utf-8 -*-
"""本地端到端复现脚本（不依赖 Hadoop/Hive）。

用 pandas 等价复现 data_pipeline.py 中的 Hive 特征工程逻辑，
再按 train_model.py / predict_model.py / evaluate_model.py 的完全一致口径，
在本地真实训练、预测、评估，产出可复现的指标与产物文件。

用途：让每个指标数字都来自真实运行结果，而非硬编码，可一键复现。
"""
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, '..', '数据源'))

# 与 data_pipeline.py 完全一致的关键参数
SPLIT_DAY = 15          # 代理标签时间窗口（天）
PREDICT_THRESHOLD = 0.50  # 预测阈值（默认阈值，精确率/召回率平衡）
C_PARAM = 100           # 逻辑回归正则化系数
TEST_SIZE = 0.3
RANDOM_STATE = 42

# 与 model_common.py 一致
FEATURE_COLS = [
    'age', 'gender', 'province', 'city', 'account_balance', 'credit_score',
    'total_spent', 'completed_orders', 'order_cnt',
    'browse_cnt', 'click_cnt', 'cart_cnt', 'fav_cnt', 'avg_dur',
]
COL_RENAME = {
    'uf_browse_count': 'browse_count', 'uf_click_count': 'click_count',
    'uf_favorite_count': 'favorite_count', 'uf_cart_count': 'cart_count',
    'hist_browse_cnt': 'browse_cnt', 'hist_click_cnt': 'click_cnt',
    'hist_cart_cnt': 'cart_cnt', 'hist_fav_cnt': 'fav_cnt',
    'hist_avg_dur': 'avg_dur', 'order_total_pay': 'total_pay',
}
CAT_COLS = ('gender', 'province', 'city')


def build_model_features():
    """复现 data_pipeline.py 的 Hive 特征工程，输出 21 列建模宽表。"""
    users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    user_features = pd.read_csv(os.path.join(DATA_DIR, 'user_features.csv'))
    behaviors = pd.read_csv(os.path.join(DATA_DIR, 'user_behaviors.csv'))
    orders = pd.read_csv(os.path.join(DATA_DIR, 'orders.csv'))

    # 4.0 最大行为时间（Hive: tmp_max_time）
    behaviors['behavior_time'] = pd.to_datetime(behaviors['behavior_time'])
    max_time = behaviors['behavior_time'].max()
    behaviors['days_before'] = (max_time - behaviors['behavior_time']).dt.days

    # 4.1 代理标签：近 SPLIT_DAY 天内有加购/收藏 -> 1（Hive: tmp_labels）
    recent = behaviors[behaviors['days_before'] <= SPLIT_DAY]
    labels = recent[recent['behavior_type'].isin(['加购', '收藏'])][['user_id']].drop_duplicates()
    labels['label'] = 1

    # 4.2 历史行为特征（窗口之外，Hive: tmp_bh_features）
    hist = behaviors[behaviors['days_before'] > SPLIT_DAY]
    bh_feat = hist.groupby('user_id').agg(
        hist_browse_cnt=('behavior_type', lambda s: (s == '浏览').sum()),
        hist_click_cnt=('behavior_type', lambda s: (s == '点击').sum()),
        hist_cart_cnt=('behavior_type', lambda s: (s == '加购').sum()),
        hist_fav_cnt=('behavior_type', lambda s: (s == '收藏').sum()),
        hist_avg_dur=('duration_seconds', 'mean'),
    ).reset_index()

    # 4.3 订单特征（Hive: tmp_order_features；同样只取 15 天窗口之外，避免未来信息泄漏）
    orders['order_date'] = pd.to_datetime(orders['order_date'])
    orders['days_before'] = (max_time - orders['order_date']).dt.days
    order_feat = orders[orders['days_before'] > SPLIT_DAY].groupby('user_id').agg(
        order_total_pay=('actual_payment', 'sum'),
        order_cnt=('order_id', 'count'),
    ).reset_index()

    # 4.4 合并宽表（Hive: user_model_features，LEFT JOIN + COALESCE 0）
    df = (users[['user_id', 'age', 'gender', 'province', 'city',
                 'account_balance', 'credit_score']]
          .merge(user_features[['user_id', 'total_spent', 'completed_orders',
                                'browse_count', 'click_count', 'favorite_count', 'cart_count']]
                 .rename(columns={'browse_count': 'uf_browse_count', 'click_count': 'uf_click_count',
                                  'favorite_count': 'uf_favorite_count', 'cart_count': 'uf_cart_count'}),
                 on='user_id', how='left')
          .merge(bh_feat, on='user_id', how='left')
          .merge(order_feat, on='user_id', how='left')
          .merge(labels, on='user_id', how='left'))
    df['label'] = df['label'].fillna(0).astype(int)

    fill_cols = ['total_spent', 'completed_orders', 'uf_browse_count', 'uf_click_count',
                 'uf_favorite_count', 'uf_cart_count', 'hist_browse_cnt', 'hist_click_cnt',
                 'hist_cart_cnt', 'hist_fav_cnt', 'hist_avg_dur', 'order_total_pay', 'order_cnt']
    for c in fill_cols:
        df[c] = df[c].fillna(0)
    return df, max_time


def prepare_features(df):
    """复现 model_common.prepare_features：重命名 + 去缺失标签 + 类别编码，返回 (df, encoders)。"""
    df = df.rename(columns=COL_RENAME).dropna(subset=['label']).copy()
    encoders = {}
    for c in CAT_COLS:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le
    return df, encoders


def main():
    print('=' * 64)
    print('  本地端到端复现：数据特征 -> 训练 -> 预测 -> 评估')
    print('=' * 64)

    wide_df, max_time = build_model_features()
    print('\n[1] 建模宽表构建完成：{} 行 x {} 列'.format(wide_df.shape[0], wide_df.shape[1]))
    print('    行为数据最大时间（标签基准）: {}'.format(max_time))
    print('    标签分布: 1={} ({}%), 0={} ({}%)'.format(
        int(wide_df['label'].sum()), round(wide_df['label'].mean() * 100, 2),
        int((1 - wide_df['label']).sum()), round((1 - wide_df['label'].mean()) * 100, 2)))

    df, encoders = prepare_features(wide_df)
    print('[2] 预处理完成（类别编码 + 缺失填充）: {} 行 x {} 列'.format(df.shape[0], df.shape[1]))
    print('    实际建模特征数: {}'.format(len(FEATURE_COLS)))

    X = df[FEATURE_COLS]
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(C=C_PARAM, class_weight='balanced',
                               solver='liblinear', max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_s, y_train)
    print('[3] 逻辑回归训练完成（C={}, class_weight=balanced, solver=liblinear）'.format(C_PARAM))

    y_prob = model.predict_proba(X_test_s)[:, 1]

    # ---- 口径 A：默认阈值 0.5（train_model.py 打印口径） ----
    y_pred_05 = model.predict(X_test_s)
    print('\n' + '-' * 64)
    print('  口径 A：默认阈值 0.5（train_model.py 的报告口径）')
    print('-' * 64)
    print('  Accuracy : {:.4f}'.format(accuracy_score(y_test, y_pred_05)))
    print('  Precision: {:.4f}'.format(precision_score(y_test, y_pred_05)))
    print('  Recall   : {:.4f}'.format(recall_score(y_test, y_pred_05)))
    print('  F1       : {:.4f}'.format(f1_score(y_test, y_pred_05)))
    print('  AUC      : {:.4f}'.format(roc_auc_score(y_test, y_prob)))

    # ---- 口径 B：统一阈值 PREDICT_THRESHOLD（与 predict/evaluate 脚本一致） ----
    y_pred_th = (y_prob >= PREDICT_THRESHOLD).astype(int)
    print('\n' + '-' * 64)
    print('  口径 B：统一阈值 {}（predict/evaluate 脚本口径，用于落地产物）'.format(PREDICT_THRESHOLD))
    print('-' * 64)
    print('  Accuracy : {:.4f}'.format(accuracy_score(y_test, y_pred_th)))
    print('  Precision: {:.4f}'.format(precision_score(y_test, y_pred_th)))
    print('  Recall   : {:.4f}'.format(recall_score(y_test, y_pred_th)))
    print('  F1       : {:.4f}'.format(f1_score(y_test, y_pred_th)))
    print('  混淆矩阵:\n{}'.format(confusion_matrix(y_test, y_pred_th)))

    # ---- 阈值扫描：找最优 F1 阈值 ----
    best_th, best_f1 = 0.5, -1
    scan = []
    for th in np.arange(0.10, 0.90, 0.02):
        p = (y_prob >= th).astype(int)
        f = f1_score(y_test, p)
        scan.append((round(th, 2), round(f, 4)))
        if f > best_f1:
            best_f1, best_th = f, round(th, 2)
    print('\n  阈值扫描（F1 最优）: threshold={}, F1={:.4f}'.format(best_th, best_f1))

    # ---- 5 折交叉验证 F1 ----
    cv_scores = cross_val_score(model, X_train_s, y_train, cv=5, scoring='f1')
    print('  交叉验证 F1 (5折): {:.4f} (+/- {:.4f})'.format(cv_scores.mean(), cv_scores.std()))

    # ---- 全量预测（predict_model.py 口径） ----
    X_all_s = scaler.transform(X)
    prob_all = model.predict_proba(X_all_s)[:, 1]
    test_index = set(X_test.index)
    result = pd.DataFrame({
        'user_id': wide_df['user_id'].values,
        'age': wide_df['age'].values,
        'gender': wide_df['gender'].values,
        'province': wide_df['province'].values,
        'city': wide_df['city'].values,
        'purchase_intent_prob': np.round(prob_all, 4),
        'is_high_purchase_intent': (prob_all >= PREDICT_THRESHOLD).astype(int),
        # 真实标签与测试集标记：供 Web 端用真实标签计算阈值-指标曲线，口径与评估报告一致
        'label': wide_df['label'].values,
        'is_test': [1 if i in test_index else 0 for i in wide_df.index],
    }).sort_values('purchase_intent_prob', ascending=False).reset_index(drop=True)
    print('\n  全量预测: {} 用户，阈值 {} 下高意向 {} 人 ({}%)'.format(
        len(result), PREDICT_THRESHOLD, int(result['is_high_purchase_intent'].sum()),
        round(result['is_high_purchase_intent'].mean() * 100, 2)))

    # ---- 特征权重 Top10 ----
    coef = pd.DataFrame({'feature': FEATURE_COLS, 'weight': model.coef_[0]})
    top = coef.reindex(coef['weight'].abs().sort_values(ascending=False).index).head(10)
    print('\n  特征权重 Top10（标准化后）:')
    for _, r in top.iterrows():
        print('    {:<16s} : {:+.4f}'.format(r['feature'], r['weight']))

    # ---- 生成评估图表（ROC + 混淆矩阵 + PR 曲线） ----
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    cm = confusion_matrix(y_test, y_pred_th)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, lw=2, label='AUC = {:.4f}'.format(roc_auc_score(y_test, y_prob)))
    axes[0].plot([0, 1], [0, 1], 'k--')
    axes[0].set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC Curve')
    axes[0].legend(loc='lower right'); axes[0].grid(True, alpha=0.3)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Non-intent', 'High-intent'], yticklabels=['Non-intent', 'High-intent'])
    axes[1].set(xlabel='Predicted', ylabel='Actual', title='Confusion Matrix')
    prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_prob)
    axes[2].plot(rec_vals, prec_vals, lw=2, color='green')
    axes[2].set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curve')
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'model_evaluation_charts.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('\n  评估图表已保存: model_evaluation_charts.png')

    # ---- 保存产物 ----
    pickle.dump({'model': model, 'scaler': scaler, 'feature_cols': FEATURE_COLS, 'encoders': encoders},
                open(os.path.join(BASE_DIR, 'model_lr.pkl'), 'wb'))
    wide_df.to_csv(os.path.join(BASE_DIR, 'user_model_features.csv'), index=False)
    result.to_csv(os.path.join(BASE_DIR, 'model_test_all_user_result.csv'), index=False)
    metrics = pd.DataFrame({
        'Metric': ['Accuracy(0.5)', 'Precision(0.5)', 'Recall(0.5)', 'F1(0.5)', 'AUC', 'CV_F1_mean'],
        'Score': [accuracy_score(y_test, y_pred_th), precision_score(y_test, y_pred_th),
                  recall_score(y_test, y_pred_th), f1_score(y_test, y_pred_th),
                  roc_auc_score(y_test, y_prob), cv_scores.mean()],
    })
    metrics.to_csv(os.path.join(BASE_DIR, 'model_evaluation_metrics.csv'), index=False)

    print('\n[4] 产物文件已保存到源代码目录:')
    for f in ['model_lr.pkl', 'user_model_features.csv',
              'model_test_all_user_result.csv', 'model_evaluation_metrics.csv']:
        print('    - {}'.format(f))
    print('\n' + '=' * 64 + '\n  完成\n' + '=' * 64)


if __name__ == '__main__':
    main()
