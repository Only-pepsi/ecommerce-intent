# -*- coding: utf-8 -*-
"""电商用户购买预测 - 数据全流程处理（CSV -> HDFS -> Hive -> MySQL）。
运行环境：CentOS 7 + Hadoop + Hive + MySQL，依赖 pandas、pymysql。
"""
import os
import shutil
import subprocess

import pandas as pd
import pymysql

from config import MYSQL_CONFIG as _BASE_MYSQL_CONFIG, MYSQL_DATABASE

# 数据源位于与代码同级的「数据源」目录（与 local_pipeline.py 保持一致）
DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '数据源'))
HDFS_BASE_PATH = '/user/hadoop/ecommerce'
HIVE_DATABASE = 'ecommerce_db'
SPLIT_DAY = 15
HIVE_EXPORT_DIR = '/tmp/hive_export_result'
MYSQL_CONFIG = dict(_BASE_MYSQL_CONFIG)
MYSQL_CONFIG['local_infile'] = 1
DATASET_FILES = {
    'users': 'users.csv', 'user_features': 'user_features.csv',
    'user_behaviors': 'user_behaviors.csv', 'orders': 'orders.csv',
    'products': 'products.csv', 'product_features': 'product_features.csv',
}
TABLE_SCHEMAS = {
    'users': '''user_id STRING, age INT, gender STRING, province STRING, city STRING,
        registration_date STRING, member_level STRING, account_balance DOUBLE, credit_score INT''',
    'user_features': '''user_id STRING, total_spent DOUBLE, order_count DOUBLE, completed_orders DOUBLE,
        avg_order_amount DOUBLE, browse_count DOUBLE, click_count DOUBLE, favorite_count DOUBLE,
        cart_count DOUBLE, days_since_last_order INT, order_frequency DOUBLE, repurchase_indicator INT,
        consumption_level STRING, member_level_score INT''',
    'user_behaviors': '''behavior_id STRING, user_id STRING, product_id STRING, behavior_type STRING,
        behavior_time STRING, duration_seconds INT''',
    'orders': '''order_id STRING, user_id STRING, product_id STRING, quantity INT, order_date STRING,
        order_status STRING, payment_method STRING, unit_price DOUBLE, total_amount DOUBLE, discount DOUBLE,
        actual_payment DOUBLE, delivery_date STRING, receive_date STRING, review_score INT, review_content STRING''',
    'products': '''product_id STRING, product_name STRING, category STRING, brand STRING, price DOUBLE, sales_count INT''',
    'product_features': '''product_id STRING, total_revenue DOUBLE, total_sales INT, completed_count INT,
        cancel_count INT, cart_add_count INT, fav_count INT, view_count INT, click_cnt INT,
        conversion_rate DOUBLE, avg_review_score DOUBLE, popularity_score DOUBLE''',
}
MODEL_COLUMNS = ('user_id,age,gender,province,city,account_balance,credit_score,'
                 'total_spent,completed_orders,uf_browse_count,uf_click_count,uf_favorite_count,'
                 'uf_cart_count,hist_browse_cnt,hist_click_cnt,hist_cart_cnt,hist_fav_cnt,hist_avg_dur,'
                 'order_total_pay,order_cnt,label')


def run_shell(cmd, check=True):
    """执行 Shell 命令并打印输出（兼容 Python 3.6）。"""
    print('[CMD] ' + cmd)
    result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = result.stdout.decode('utf-8', errors='replace') if result.stdout else ''
    err = result.stderr.decode('utf-8', errors='replace') if result.stderr else ''
    if out:
        print(out.strip())
    if err:
        print(err.strip())
    if check and result.returncode != 0:
        raise RuntimeError('命令执行失败 (code={}): {}'.format(result.returncode, cmd))
    return result


def run_hdfs_cmd(cmd):
    return run_shell('hdfs dfs ' + cmd)


def run_hive_sql(sql):
    tmp_file = '/tmp/hive_tmp.sql'
    with open(tmp_file, 'w', encoding='utf-8') as f:
        f.write(sql)
    return run_shell('hive -f ' + tmp_file)


def read_datasets(selected_files=None):
    """读取 CSV 数据集，返回 {表名: DataFrame}。"""
    if selected_files is None:
        selected_files = list(DATASET_FILES.values())
    datasets = {}
    for name, filename in DATASET_FILES.items():
        if filename not in selected_files:
            continue
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            print('[WARN] 文件不存在，跳过: ' + filepath)
            continue
        df = pd.read_csv(filepath)
        datasets[name] = df
        print('[OK] 读取 {}: {} 行, {} 列'.format(filename, df.shape[0], df.shape[1]))
    return datasets


def upload_to_hdfs(datasets):
    """将数据集上传到 HDFS，每张表一个独立目录（Hive 外部表要求 LOCATION 是目录）。"""
    for name, df in datasets.items():
        filename = DATASET_FILES[name]
        table_dir = '{}/{}'.format(HDFS_BASE_PATH, name)
        hdfs_file = '{}/{}'.format(table_dir, filename)
        run_hdfs_cmd('-rm -r -f ' + table_dir)
        run_hdfs_cmd('-mkdir -p ' + table_dir)
        local_tmp = os.path.join(DATA_DIR, '_tmp_' + filename)
        df.to_csv(local_tmp, index=False, encoding='utf-8')
        run_hdfs_cmd('-put {} {}'.format(local_tmp, hdfs_file))
        os.remove(local_tmp)
        print('[OK] {} -> HDFS {}'.format(filename, hdfs_file))
    print('\n--- HDFS 文件列表 ---')
    run_hdfs_cmd('-ls -R ' + HDFS_BASE_PATH)


def create_hive_tables(datasets):
    """在 Hive 中建库并建立 6 张外部表。"""
    run_hive_sql('CREATE DATABASE IF NOT EXISTS {};\nUSE {};'.format(HIVE_DATABASE, HIVE_DATABASE))
    print('[OK] Hive 数据库创建/切换完成')
    for name in datasets:
        if name not in TABLE_SCHEMAS:
            continue
        run_hive_sql('''
            USE {db};
            DROP TABLE IF EXISTS {name};
            CREATE EXTERNAL TABLE IF NOT EXISTS {name} ({schema})
            ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
            STORED AS TEXTFILE
            LOCATION '{base}/{name}'
            TBLPROPERTIES ("skip.header.line.count"="1");
        '''.format(db=HIVE_DATABASE, name=name, schema=TABLE_SCHEMAS[name], base=HDFS_BASE_PATH))
        print('[OK] Hive 表 {} 创建完成'.format(name))
    print('\n--- Hive 表列表 ---')
    run_hive_sql('USE {}; SHOW TABLES;'.format(HIVE_DATABASE))


def preprocess_in_hive():
    """在 Hive 中完成预处理与特征提取：4 张临时表 + 合并宽表。"""
    db = HIVE_DATABASE
    # 4.0 最大行为时间（Hive 不支持在子查询中嵌套关联子查询，先落表）
    run_hive_sql('''
        USE {db};
        DROP TABLE IF EXISTS tmp_max_time;
        CREATE TABLE tmp_max_time AS SELECT MAX(behavior_time) AS max_time FROM user_behaviors;
    '''.format(db=db))
    print('[OK] 最大行为时间表 tmp_max_time 创建完成')
    # 4.1 代理标签：近 SPLIT_DAY 天内出现加购/收藏记为 1
    run_hive_sql('''
        USE {db};
        DROP TABLE IF EXISTS tmp_labels;
        CREATE TABLE tmp_labels AS
        SELECT ub.user_id,
               CASE WHEN SUM(CASE WHEN ub.behavior_type IN ('加购','收藏') THEN 1 ELSE 0 END) > 0 THEN 1 ELSE 0 END AS label
        FROM (
            SELECT bh.user_id, bh.behavior_type, DATEDIFF(mt.max_time, bh.behavior_time) AS days_before
            FROM user_behaviors bh CROSS JOIN tmp_max_time mt
        ) ub
        WHERE ub.days_before <= {days}
        GROUP BY ub.user_id;
    '''.format(db=db, days=SPLIT_DAY))
    print('[OK] 标签表 tmp_labels 创建完成')
    # 4.2 历史行为特征（窗口之外）
    run_hive_sql('''
        USE {db};
        DROP TABLE IF EXISTS tmp_bh_features;
        CREATE TABLE tmp_bh_features AS
        SELECT bh.user_id,
               SUM(CASE WHEN bh.behavior_type='浏览' THEN 1 ELSE 0 END) AS hist_browse_cnt,
               SUM(CASE WHEN bh.behavior_type='点击' THEN 1 ELSE 0 END) AS hist_click_cnt,
               SUM(CASE WHEN bh.behavior_type='加购' THEN 1 ELSE 0 END) AS hist_cart_cnt,
               SUM(CASE WHEN bh.behavior_type='收藏' THEN 1 ELSE 0 END) AS hist_fav_cnt,
               AVG(bh.duration_seconds) AS hist_avg_dur
        FROM (
            SELECT bh2.user_id, bh2.behavior_type, bh2.duration_seconds,
                   DATEDIFF(mt.max_time, bh2.behavior_time) AS days_before
            FROM user_behaviors bh2 CROSS JOIN tmp_max_time mt
        ) bh
        WHERE bh.days_before > {days}
        GROUP BY bh.user_id;
    '''.format(db=db, days=SPLIT_DAY))
    print('[OK] 历史行为特征表 tmp_bh_features 创建完成')
    # 4.3 订单特征（只取 15 天窗口之外，与历史行为特征同口径，避免未来信息泄漏）
    run_hive_sql('''
        USE {db};
        DROP TABLE IF EXISTS tmp_order_features;
        CREATE TABLE tmp_order_features AS
        SELECT o.user_id, SUM(o.actual_payment) AS order_total_pay, COUNT(o.order_id) AS order_cnt
        FROM (
            SELECT ord.user_id, ord.actual_payment, ord.order_id,
                   DATEDIFF(mt.max_time, ord.order_date) AS days_before
            FROM orders ord CROSS JOIN tmp_max_time mt
        ) o
        WHERE o.days_before > {days}
        GROUP BY o.user_id;
    '''.format(db=db, days=SPLIT_DAY))
    print('[OK] 订单特征表 tmp_order_features 创建完成')
    merge_model_features()


def merge_model_features():
    """4.4 合并所有特征 -> 最终建模表 user_model_features（列名已去重，避免 MySQL 导入冲突）。"""
    db = HIVE_DATABASE
    run_hive_sql('''
        USE {db};
        DROP TABLE IF EXISTS user_model_features;
        CREATE TABLE user_model_features AS
        SELECT u.user_id, u.age, u.gender, u.province, u.city, u.account_balance, u.credit_score,
               COALESCE(uf.total_spent, 0)       AS total_spent,
               COALESCE(uf.completed_orders, 0)  AS completed_orders,
               COALESCE(uf.browse_count, 0)      AS uf_browse_count,
               COALESCE(uf.click_count, 0)       AS uf_click_count,
               COALESCE(uf.favorite_count, 0)    AS uf_favorite_count,
               COALESCE(uf.cart_count, 0)        AS uf_cart_count,
               COALESCE(bf.hist_browse_cnt, 0)   AS hist_browse_cnt,
               COALESCE(bf.hist_click_cnt, 0)    AS hist_click_cnt,
               COALESCE(bf.hist_cart_cnt, 0)     AS hist_cart_cnt,
               COALESCE(bf.hist_fav_cnt, 0)      AS hist_fav_cnt,
               COALESCE(bf.hist_avg_dur, 0)      AS hist_avg_dur,
               COALESCE(ord.order_total_pay, 0)  AS order_total_pay,
               COALESCE(ord.order_cnt, 0)        AS order_cnt,
               COALESCE(lb.label, 0)             AS label
        FROM users u
        LEFT JOIN user_features uf       ON u.user_id = uf.user_id
        LEFT JOIN tmp_bh_features bf     ON u.user_id = bf.user_id
        LEFT JOIN tmp_order_features ord ON u.user_id = ord.user_id
        LEFT JOIN tmp_labels lb          ON u.user_id = lb.user_id;
    '''.format(db=db))
    print('[OK] 最终建模特征表 user_model_features 创建完成')
    print('\n--- 特征表前5行 ---')
    run_hive_sql('USE {}; SELECT * FROM user_model_features LIMIT 5;'.format(db))


def export_to_mysql():
    """将 Hive 中 user_model_features 导出并导入 MySQL。"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    with conn.cursor() as cursor:
        cursor.execute('CREATE DATABASE IF NOT EXISTS `{}` DEFAULT CHARACTER SET utf8mb4'.format(MYSQL_DATABASE))
        cursor.execute('USE `{}`'.format(MYSQL_DATABASE))
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_model_features (
                user_id VARCHAR(20) PRIMARY KEY, age INT, gender VARCHAR(10), province VARCHAR(20), city VARCHAR(20),
                account_balance DOUBLE DEFAULT 0, credit_score INT, total_spent DOUBLE DEFAULT 0,
                completed_orders DOUBLE DEFAULT 0, uf_browse_count DOUBLE DEFAULT 0, uf_click_count DOUBLE DEFAULT 0,
                uf_favorite_count DOUBLE DEFAULT 0, uf_cart_count DOUBLE DEFAULT 0, hist_browse_cnt DOUBLE DEFAULT 0,
                hist_click_cnt DOUBLE DEFAULT 0, hist_cart_cnt DOUBLE DEFAULT 0, hist_fav_cnt DOUBLE DEFAULT 0,
                hist_avg_dur DOUBLE DEFAULT 0, order_total_pay DOUBLE DEFAULT 0, order_cnt DOUBLE DEFAULT 0,
                label INT DEFAULT 0
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        ''')
    conn.commit()
    conn.close()
    print('[OK] MySQL 表 user_model_features 创建完成')

    # Hive 导出到本地目录，再合并多个 part 文件并补表头
    if os.path.exists(HIVE_EXPORT_DIR):
        shutil.rmtree(HIVE_EXPORT_DIR)
    os.makedirs(HIVE_EXPORT_DIR)
    run_hive_sql('''
        USE {db};
        INSERT OVERWRITE LOCAL DIRECTORY '{out}'
        ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
        SELECT * FROM user_model_features;
    '''.format(db=HIVE_DATABASE, out=HIVE_EXPORT_DIR))
    print('[OK] Hive 数据导出到本地 {}/'.format(HIVE_EXPORT_DIR))

    local_export = '/tmp/user_model_features.csv'
    files = os.listdir(HIVE_EXPORT_DIR)
    part_files = sorted(f for f in files if f.startswith(('part-', '000000'))) or sorted(
        f for f in files if os.path.isfile(os.path.join(HIVE_EXPORT_DIR, f)))
    with open(local_export, 'w', encoding='utf-8') as outfile:
        outfile.write(MODEL_COLUMNS + '\n')
        for pf in part_files:
            with open(os.path.join(HIVE_EXPORT_DIR, pf), 'r', encoding='utf-8') as infile:
                outfile.write(infile.read())
    print('[OK] 合并导出文件 -> ' + local_export)

    conn = pymysql.connect(**MYSQL_CONFIG)
    with conn.cursor() as cursor:
        cursor.execute('USE `{}`'.format(MYSQL_DATABASE))
        cursor.execute('TRUNCATE TABLE user_model_features')
        cursor.execute('''
            LOAD DATA LOCAL INFILE '{path}'
            INTO TABLE user_model_features
            FIELDS TERMINATED BY ',' LINES TERMINATED BY '\\n' IGNORE 1 LINES
            ({cols})
        '''.format(path=local_export, cols=MODEL_COLUMNS))
        conn.commit()
        cursor.execute('SELECT COUNT(*) FROM user_model_features')
        count = cursor.fetchone()[0]
        print('[OK] MySQL 导入完成，共 {} 条记录'.format(count))
        cursor.execute('SELECT * FROM user_model_features LIMIT 5')
        print('  列名: {}'.format([d[0] for d in cursor.description]))
        for row in cursor.fetchall():
            print('  {}'.format(row))
    conn.close()


def main(selected_files=None):
    print('=' * 60 + '\n  电商用户购买预测 - 数据全流程处理\n' + '=' * 60)
    print('\n【第一步】读取 CSV 数据集\n' + '-' * 40)
    datasets = read_datasets(selected_files)
    if not datasets:
        print('[ERROR] 没有读取到任何数据集，请检查文件路径')
        return
    print('\n【第二步】上传数据到 HDFS\n' + '-' * 40)
    upload_to_hdfs(datasets)
    print('\n【第三步】Hive 建库建表\n' + '-' * 40)
    create_hive_tables(datasets)
    print('\n【第四步】Hive 数据预处理 + 特征提取\n' + '-' * 40)
    preprocess_in_hive()
    print('\n【第五步】结果导入 MySQL\n' + '-' * 40)
    export_to_mysql()
    print('\n' + '=' * 60 + '\n  全流程执行完成！\n' + '=' * 60)


if __name__ == '__main__':
    main()
