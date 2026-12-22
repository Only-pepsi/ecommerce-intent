# -*- coding: utf-8 -*-
"""训练 / 评估 / 预测脚本共用：MySQL 读取、列名映射、缺失填充、类别编码。"""
import pymysql
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import MYSQL_CONFIG, MYSQL_DATABASE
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
FILL_COLS = [
    'total_spent', 'completed_orders', 'browse_count', 'click_count', 'favorite_count',
    'cart_count', 'browse_cnt', 'click_cnt', 'cart_cnt', 'fav_cnt', 'avg_dur', 'total_pay', 'order_cnt',
]
CAT_COLS = ('gender', 'province', 'city')


def load_model_features():
    """从 MySQL 读取 user_model_features 全量数据。"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute('USE `{}`'.format(MYSQL_DATABASE))
    cursor.execute('SELECT * FROM user_model_features')
    cols = [d[0] for d in cursor.description]
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    df = pd.DataFrame(rows, columns=cols)
    print('[OK] 从 MySQL 读取数据: {} 行, {} 列'.format(df.shape[0], df.shape[1]))
    return df


def encode_categories(df, encoders=None):
    """类别编码：传入 encoders 时用 transform（预测阶段），否则 fit_transform 并记录（训练阶段）。"""
    encoders = dict(encoders) if encoders else {}
    for c in CAT_COLS:
        if c in df.columns:
            if c in encoders:
                df[c] = encoders[c].transform(df[c].astype(str))
            else:
                le = LabelEncoder()
                df[c] = le.fit_transform(df[c].astype(str))
                encoders[c] = le
    return df, encoders


def prepare_features(df, encoders=None):
    """列名映射 + 去缺失标签 + 缺失填 0 + 类别编码，返回 (DataFrame, encoders)。"""
    df = df.rename(columns=COL_RENAME).dropna(subset=['label']).copy()
    for c in FILL_COLS:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    df, encoders = encode_categories(df, encoders)
    return df, encoders
