# -*- coding: utf-8 -*-
"""大数据电商预测平台 - Flask Web 应用（兼容 Python 3.6 / CentOS 7）。"""
import csv
import os
import sys
import threading
import subprocess
import uuid
from datetime import datetime

import pymysql
from flask import Flask, jsonify, render_template, request, send_file

from config import MYSQL_CONFIG, MYSQL_DATABASE

app = Flask(__name__)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_SOURCE_DIR = os.path.normpath(os.path.join(PROJECT_DIR, '..', '数据源'))
HDFS_BASE_PATH = '/user/hadoop/ecommerce'
HIVE_DATABASE = 'ecommerce_db'
CSV_FILES = ['users.csv', 'user_features.csv', 'user_behaviors.csv',
             'orders.csv', 'products.csv', 'product_features.csv']

# ============================================================
# 任务管理：内存任务表 + 后台线程流式执行外部命令
# ============================================================
tasks_lock = threading.Lock()
tasks_store = {}


def create_task(task_type, description):
    task_id = str(uuid.uuid4())[:8]
    task = {'task_id': task_id, 'type': task_type, 'status': 'running', 'message': description,
            'log': '', 'start_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'end_time': ''}
    with tasks_lock:
        tasks_store[task_id] = task
    return task_id


def update_task(task_id, status=None, message=None, log_line=None):
    with tasks_lock:
        task = tasks_store.get(task_id)
        if not task:
            return
        if status:
            task['status'] = status
        if message:
            task['message'] = message
        if log_line:
            task['log'] += log_line + '\n'
        if status in ('success', 'failed'):
            task['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def run_stream(cmd, task_id, ok_msg, fail_msg, err_msg, cwd=None):
    """运行命令并逐行捕获输出到任务日志，结束后更新任务状态。"""
    try:
        process = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   bufsize=1, universal_newlines=True)
        for line in iter(process.stdout.readline, ''):
            line = line.rstrip('\n')
            if line:
                update_task(task_id, log_line=line)
        process.stdout.close()
        return_code = process.wait()
        if return_code == 0:
            update_task(task_id, status='success', message=ok_msg)
        else:
            update_task(task_id, status='failed', message=fail_msg.format(return_code))
    except Exception as e:
        update_task(task_id, status='failed', message=err_msg.format(e), log_line='ERROR: {}'.format(e))


def run_script_background(script_name, task_id):
    update_task(task_id, message='Starting {}...'.format(script_name))
    run_stream([sys.executable, os.path.join(PROJECT_DIR, script_name)], task_id,
               '{} completed successfully.'.format(script_name),
               '{} failed with return code {}.'.format(script_name, '{}'),
               '{} error: {}'.format(script_name, '{}'), cwd=PROJECT_DIR)


def run_command_background(cmd_list, task_id, description):
    update_task(task_id, message=description)
    run_stream(cmd_list, task_id, 'Command completed successfully.',
               'Command failed with return code {}.', 'Command error: {}')


# ============================================================
# 工具函数
# ============================================================
def get_mysql_connection():
    return pymysql.connect(database=MYSQL_DATABASE, **MYSQL_CONFIG, cursorclass=pymysql.cursors.DictCursor)


def run_shell_command(cmd_list):
    """执行命令并返回 (returncode, stdout, stderr)。"""
    try:
        process = subprocess.Popen(cmd_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   universal_newlines=True)
        stdout, stderr = process.communicate()
        return process.returncode, stdout.strip(), stderr.strip()
    except Exception as e:
        return -1, '', str(e)


def read_csv_file(filepath, limit=20):
    """读取 CSV 为字典列表，limit=None 表示读取全部。"""
    if not os.path.exists(filepath):
        return None, 'File not found'
    try:
        # utf-8-sig：兼容带 BOM 的 CSV 文件，自动去除首列名前的 \ufeff
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            rows = []
            for i, row in enumerate(csv.DictReader(f)):
                if limit is not None and i >= limit:
                    break
                rows.append(row)
        return rows, None
    except Exception as e:
        return None, str(e)


def safe_float(value, default=0.0):
    try:
        return default if value in (None, '') else float(value)
    except Exception:
        return default


def safe_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


def read_all_csv_rows(filename):
    """读取数据源目录下的源表 CSV（6 张业务表位于 ../数据源/）。"""
    filepath = os.path.join(DATA_SOURCE_DIR, os.path.basename(filename))
    if not os.path.exists(filepath):
        return []
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def count_by_key(rows, key, limit=None):
    counter = {}
    for row in rows:
        name = row.get(key) or '未知'
        counter[name] = counter.get(name, 0) + 1
    items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
    if limit:
        items = items[:limit]
    return [{'name': k, 'value': v} for k, v in items]


def normalize_china_province(name):
    """短省名 -> ECharts 中国地图全称。"""
    province_map = {
        '新疆': '新疆维吾尔自治区', '西藏': '西藏自治区', '内蒙古': '内蒙古自治区',
        '广西': '广西壮族自治区', '宁夏': '宁夏回族自治区', '北京': '北京市',
        '天津': '天津市', '上海': '上海市', '重庆': '重庆市', '河北': '河北省',
        '山西': '山西省', '辽宁': '辽宁省', '吉林': '吉林省', '黑龙江': '黑龙江省',
        '江苏': '江苏省', '浙江': '浙江省', '安徽': '安徽省', '福建': '福建省',
        '江西': '江西省', '山东': '山东省', '河南': '河南省', '湖北': '湖北省',
        '湖南': '湖南省', '广东': '广东省', '海南': '海南省', '四川': '四川省',
        '贵州': '贵州省', '云南': '云南省', '陕西': '陕西省', '甘肃': '甘肃省',
        '青海': '青海省', '台湾': '台湾省', '香港': '香港特别行政区', '澳门': '澳门特别行政区',
    }
    return province_map.get(name, name) if name else '未知'


def numeric_histogram(values, bins=10):
    values = [safe_float(v) for v in values if v not in (None, '')]
    if not values:
        return {'labels': [], 'values': []}
    min_v, max_v = min(values), max(values)
    if min_v == max_v:
        return {'labels': [str(round(min_v, 2))], 'values': [len(values)]}
    step = (max_v - min_v) / float(bins)
    counts = [0] * bins
    for value in values:
        counts[min(int((value - min_v) / step), bins - 1)] += 1
    labels = ['{:.2f}-{:.2f}'.format(min_v + i * step, min_v + (i + 1) * step) for i in range(bins)]
    return {'labels': labels, 'values': counts}


# ============================================================
# 页面与运行环境
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/env', methods=['GET'])
def get_env_info():
    def pick(cmd, err_prefix):
        rc, out, err = run_shell_command(cmd)
        return out if rc == 0 else (err_prefix + err)

    rc, mysql_out, _ = run_shell_command(['systemctl', 'is-active', 'mysqld'])
    if rc != 0:
        rc, mysql_out, _ = run_shell_command(['service', 'mysqld', 'status'])
    return jsonify({
        'python_version': sys.version,
        'pip_packages': pick([sys.executable, '-m', 'pip', 'list', '--format=columns'], 'Error: '),
        'hadoop_status': pick(['jps'], 'Error: '),
        'hive_version': pick(['hive', '--version'], 'Hive command not available or error: '),
        'mysql_status': mysql_out.strip() if rc == 0 else 'MySQL status check failed',
    })


@app.route('/api/env/install', methods=['POST'])
def install_package():
    package = request.get_json(force=True).get('package', '').strip()
    if not package:
        return jsonify({'success': False, 'message': 'Package name is required.'}), 400
    task_id = create_task('env_install', 'Installing pip package: {}'.format(package))

    def do_install():
        update_task(task_id, message='Installing {}...'.format(package))
        run_stream([sys.executable, '-m', 'pip', 'install', package], task_id,
                   'Package {} installed successfully.'.format(package),
                   'Failed to install {}.'.format(package), 'Error: {}')

    threading.Thread(target=do_install, daemon=True).start()
    return jsonify({'success': True, 'task_id': task_id, 'message': 'Installation started.'})


# ============================================================
# HDFS / Hive 存储管理
# ============================================================
@app.route('/api/hdfs/status', methods=['GET'])
def hdfs_status():
    rc, out, err = run_shell_command(['hdfs', 'dfsadmin', '-report'])
    if rc != 0:
        return jsonify({'success': False, 'message': 'Failed to get HDFS status: {}'.format(err)})
    return jsonify({'success': True, 'report': out})


@app.route('/api/hdfs/files', methods=['GET'])
def hdfs_files():
    rc, out, err = run_shell_command(['hdfs', 'dfs', '-ls', '-R', HDFS_BASE_PATH])
    if rc != 0:
        return jsonify({'success': True, 'files': [], 'message': 'No files found or error: {}'.format(err)})
    files = []
    for line in out.strip().split('\n'):
        parts = line.strip().split()
        if line.startswith('Found') or len(parts) < 8:
            continue
        files.append({'permission': parts[0], 'replication': parts[1], 'owner': parts[2], 'group': parts[3],
                      'size': parts[4], 'date': ' '.join(parts[5:7]), 'path': parts[7]})
    return jsonify({'success': True, 'files': files, 'count': len(files)})


@app.route('/api/hdfs/upload', methods=['POST'])
def hdfs_upload():
    filename = request.get_json(force=True).get('filename', '').strip()
    filename = os.path.basename(filename)
    if not filename:
        return jsonify({'success': False, 'message': 'Filename is required.'}), 400
    local_path = os.path.join(DATA_SOURCE_DIR, filename)
    if not os.path.exists(local_path):
        return jsonify({'success': False, 'message': 'File {} not found.'.format(filename)}), 400
    hdfs_path = HDFS_BASE_PATH + '/' + filename
    task_id = create_task('hdfs_upload', 'Uploading {} to HDFS'.format(filename))
    threading.Thread(target=run_command_background, daemon=True, args=(
        ['hdfs', 'dfs', '-put', '-f', local_path, hdfs_path], task_id,
        'Uploading {} to {}'.format(filename, hdfs_path))).start()
    return jsonify({'success': True, 'task_id': task_id, 'message': 'Upload started.'})


@app.route('/api/hdfs/upload-file', methods=['POST'])
def hdfs_upload_file():
    """浏览器选择 CSV 上传到项目目录，再上传 HDFS。"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': '没有接收到文件。'}), 400
    upload_file = request.files['file']
    filename = os.path.basename((upload_file.filename or '').replace('\\', '/')).strip()
    if not filename:
        return jsonify({'success': False, 'message': '文件名不能为空。'}), 400
    if not filename.lower().endswith('.csv'):
        return jsonify({'success': False, 'message': '只支持上传 .csv 文件。'}), 400
    if '..' in filename or '/' in filename or '\\' in filename:
        return jsonify({'success': False, 'message': '文件名不合法。'}), 400
    local_path = os.path.join(PROJECT_DIR, filename)
    upload_file.save(local_path)
    hdfs_path = HDFS_BASE_PATH + '/' + filename
    task_id = create_task('hdfs_upload', 'Uploading selected CSV {} to HDFS'.format(filename))
    threading.Thread(target=run_command_background, daemon=True, args=(
        ['hdfs', 'dfs', '-put', '-f', local_path, hdfs_path], task_id,
        'Uploading selected CSV {} to {}'.format(filename, hdfs_path))).start()
    return jsonify({'success': True, 'task_id': task_id, 'filename': filename,
                    'message': '{} 已接收，正在上传到 HDFS。'.format(filename)})


@app.route('/api/hive/tables', methods=['GET'])
def hive_tables():
    rc, out, err = run_shell_command(['hive', '-e', 'USE {}; SHOW TABLES;'.format(HIVE_DATABASE), '--silent'])
    if rc != 0:
        return jsonify({'success': False, 'message': 'Failed to list Hive tables: {}'.format(err)})
    tables = [l.strip() for l in out.strip().split('\n') if l.strip() and not l.startswith('WARN')]
    return jsonify({'success': True, 'tables': tables})


@app.route('/api/hive/data/<table_name>', methods=['GET'])
def hive_data(table_name):
    # 白名单校验：表名仅允许字母/数字/下划线，杜绝 SQL 注入
    import re
    if not re.fullmatch(r'[A-Za-z0-9_]+', table_name):
        return jsonify({'success': False, 'message': 'Invalid table name.'}), 400
    rc, out, err = run_shell_command(
        ['hive', '-e', 'SELECT * FROM {}.{} LIMIT 20;'.format(HIVE_DATABASE, table_name), '--silent'])
    if rc != 0:
        return jsonify({'success': False, 'message': 'Failed to query table: {}'.format(err)})
    lines = [l for l in out.strip().split('\n')
             if l.strip() and not l.startswith('WARN') and not l.startswith('INFO')]
    return jsonify({'success': True, 'raw_output': '\n'.join(lines)})


@app.route('/api/hive/mysql-export', methods=['POST'])
def hive_mysql_export():
    """复用 data_pipeline.py 完成 Hive -> MySQL 导出（会重跑完整流水线）。"""
    task_id = create_task('hive_export', 'Running data_pipeline.py for Hive -> MySQL export')
    update_task(task_id, log_line='方案B：复用 data_pipeline.py 的完整流程，避免单独调用 Sqoop 或临时 Hive 导出逻辑。')
    update_task(task_id, log_line='注意：该操作会重新执行 CSV -> HDFS -> Hive -> MySQL 的完整数据流水线。')
    threading.Thread(target=run_script_background, args=('data_pipeline.py', task_id), daemon=True).start()
    return jsonify({'success': True, 'task_id': task_id,
                    'message': 'data_pipeline.py started for Hive -> MySQL export.'})


# ============================================================
# 数据展示：CSV / MySQL / 预测结果 + 可视化
# ============================================================
@app.route('/api/datasets', methods=['GET'])
def list_datasets():
    files = []
    for f in CSV_FILES:
        filepath = os.path.join(DATA_SOURCE_DIR, f)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            unit = ('{:.2f} KB'.format(size / 1024.0) if size < 1024 * 1024
                    else '{:.2f} MB'.format(size / (1024.0 * 1024.0)))
            files.append({'name': f, 'size': size, 'size_human': unit})
    return jsonify({'success': True, 'files': files})


@app.route('/api/datasets/<filename>', methods=['GET'])
def preview_dataset(filename):
    safe_filename = os.path.basename(filename)
    filepath = os.path.join(DATA_SOURCE_DIR, safe_filename)
    rows, error = read_csv_file(filepath, limit=20)
    if error:
        return jsonify({'success': False, 'message': error}), 404
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            total = sum(1 for _ in f) - 1
    except Exception:
        total = -1
    return jsonify({'success': True, 'data': rows, 'total_rows': total, 'filename': safe_filename})


@app.route('/api/datasets/visualization', methods=['GET'])
def csv_visualization():
    """CSV 原始数据聚合可视化。"""
    try:
        orders = read_all_csv_rows('orders.csv')
        product_features = read_all_csv_rows('product_features.csv')
        users = read_all_csv_rows('users.csv')
        overview = [{'name': f.replace('.csv', ''), 'value': len(read_all_csv_rows(f))} for f in CSV_FILES]

        daily = {}
        for row in orders:
            date_value = (row.get('order_date') or '')[:10]
            if date_value:
                daily[date_value] = daily.get(date_value, 0) + 1
        order_trend_items = sorted(daily.items())[-30:]

        top_products = []
        try:  # 销量 TOP10：合并 product_features 与 products，按 total_sales 降序
            import pandas as pd
            pf_path = os.path.join(DATA_SOURCE_DIR, 'product_features.csv')
            pd_path = os.path.join(DATA_SOURCE_DIR, 'products.csv')
            if os.path.exists(pf_path) and os.path.exists(pd_path):
                df_pf, df_prod = pd.read_csv(pf_path), pd.read_csv(pd_path)
                cols = ('product_id' in df_pf.columns and 'product_id' in df_prod.columns
                        and 'total_sales' in df_pf.columns and 'product_name' in df_prod.columns)
                if cols:
                    top10 = pd.merge(df_pf, df_prod, on='product_id').sort_values('total_sales', ascending=False).head(10)
                    top_products = [{'name': str(n), 'value': float(v)} for n, v in
                                    zip(top10['product_name'].tolist(), top10['total_sales'].tolist())]
        except Exception:
            top_products = []

        conversion_values = [safe_float(row.get('conversion_rate')) for row in product_features]
        province_count = {}
        for row in users:
            province = normalize_china_province(row.get('province'))
            if province != '未知':
                province_count[province] = province_count.get(province, 0) + 1
        return jsonify({
            'success': True,
            'overview': overview,
            'order_trend': {'dates': [x[0] for x in order_trend_items], 'values': [x[1] for x in order_trend_items]},
            'top_products': top_products,
            'conversion_histogram': numeric_histogram(conversion_values, bins=12),
            'province_map': [{'name': k, 'value': v} for k, v in province_count.items()],
            'province_map_max': max(province_count.values()) if province_count else 0,
            'member_levels': count_by_key(users, 'member_level'),
            'order_status': count_by_key(orders, 'order_status'),
        })
    except Exception as e:
        return jsonify({'success': False, 'message': 'CSV visualization error: {}'.format(str(e))})


@app.route('/api/mysql/data', methods=['GET'])
def mysql_data_preview():
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute('SELECT * FROM user_model_features LIMIT 20')
            rows = cursor.fetchall()
        conn.close()
        return jsonify({'success': True, 'data': rows})
    except Exception as e:
        return jsonify({'success': False, 'message': 'MySQL error: {}'.format(str(e))})


@app.route('/api/mysql/visualization', methods=['GET'])
def mysql_visualization():
    """基于 MySQL user_model_features 的统计可视化。"""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute('''SELECT COUNT(*) AS total_users, SUM(COALESCE(label,0)) AS positive_users,
                AVG(COALESCE(total_spent,0)) AS avg_spent, AVG(COALESCE(order_cnt,0)) AS avg_order_cnt,
                AVG(COALESCE(hist_browse_cnt,0)) AS avg_browse, AVG(COALESCE(hist_click_cnt,0)) AS avg_click,
                AVG(COALESCE(hist_cart_cnt,0)) AS avg_cart FROM user_model_features''')
            summary = cursor.fetchone()
            cursor.execute('SELECT province AS name, COUNT(*) AS value FROM user_model_features '
                           'GROUP BY province ORDER BY value DESC LIMIT 10')
            province = cursor.fetchall()
            cursor.execute('''SELECT
                SUM(CASE WHEN COALESCE(total_spent,0)=0 THEN 1 ELSE 0 END) AS no_spend,
                SUM(CASE WHEN COALESCE(total_spent,0)>0 AND COALESCE(total_spent,0)<1000 THEN 1 ELSE 0 END) AS low_spend,
                SUM(CASE WHEN COALESCE(total_spent,0)>=1000 AND COALESCE(total_spent,0)<5000 THEN 1 ELSE 0 END) AS mid_spend,
                SUM(CASE WHEN COALESCE(total_spent,0)>=5000 THEN 1 ELSE 0 END) AS high_spend
                FROM user_model_features''')
            value_segments = cursor.fetchone()
        conn.close()
        total_users, positive_users = safe_int(summary.get('total_users')), safe_int(summary.get('positive_users'))
        avg_browse = round(safe_float(summary.get('avg_browse')), 2)
        avg_click = round(safe_float(summary.get('avg_click')), 2)
        avg_cart = round(safe_float(summary.get('avg_cart')), 2)
        max_behavior = max(avg_browse, avg_click, avg_cart, 1)
        return jsonify({
            'success': True,
            'summary': {
                'total_users': total_users, 'positive_users': positive_users,
                'negative_users': max(total_users - positive_users, 0),
                'positive_rate': round(positive_users * 100.0 / total_users, 2) if total_users else 0,
                'avg_spent': round(safe_float(summary.get('avg_spent')), 2),
                'avg_order_cnt': round(safe_float(summary.get('avg_order_cnt')), 2),
            },
            'province': [{'name': r.get('name') or '未知', 'value': safe_int(r.get('value'))} for r in province],
            'behavior_profile': [
                {'name': '浏览', 'value': avg_browse, 'max': round(max_behavior * 1.2, 2)},
                {'name': '点击', 'value': avg_click, 'max': round(max_behavior * 1.2, 2)},
                {'name': '加购', 'value': avg_cart, 'max': round(max_behavior * 1.2, 2)},
            ],
            'value_segments': [
                {'name': '无消费', 'value': safe_int(value_segments.get('no_spend'))},
                {'name': '低消费', 'value': safe_int(value_segments.get('low_spend'))},
                {'name': '中消费', 'value': safe_int(value_segments.get('mid_spend'))},
                {'name': '高消费', 'value': safe_int(value_segments.get('high_spend'))},
            ],
        })
    except Exception as e:
        return jsonify({'success': False, 'message': 'MySQL visualization error: {}'.format(str(e))})


@app.route('/api/mysql/predictions', methods=['GET'])
def mysql_predictions():
    rows, error = read_csv_file(os.path.join(PROJECT_DIR, 'model_test_all_user_result.csv'), limit=50)
    if error:
        return jsonify({'success': False, 'message': error}), 404
    return jsonify({'success': True, 'data': rows})


@app.route('/api/mysql/predictions/visualization', methods=['GET'])
def prediction_visualization():
    """预测结果可视化：意向分布、阈值性能曲线、Top30 vs 全体雷达、地域聚集 TOP10。"""
    full_rows, error = read_csv_file(os.path.join(PROJECT_DIR, 'model_test_all_user_result.csv'), limit=None)
    if error:
        return jsonify({'success': False, 'message': error}), 404
    top50_rows = full_rows[:50]
    try:
        total = len(full_rows)
        prob_values = [safe_float(r.get('purchase_intent_prob')) for r in full_rows]
        avg_prob = round(sum(prob_values) / total, 4) if total else 0
        max_prob = round(max(prob_values), 4) if prob_values else 0
        min_prob = round(min(prob_values), 4) if prob_values else 0

        # 1) 意向分布：直接按结果文件中的 is_high_purchase_intent 字段统计
        high = sum(1 for r in full_rows if safe_int(r.get('is_high_purchase_intent')) == 1)
        low = total - high
        intent_ratio = round(high * 1.0 / total, 4) if total else 0

        # 2) 阈值灵敏度曲线：用结果文件中的真实标签 label 计算 Precision/Recall/F1，
        #    存在 is_test 标记时只取测试集（1500 人），与评估报告口径一致；缺少 label 时返回空曲线。
        thresholds_vals = [round(0.1 + 0.02 * i, 2) for i in range(40)]
        precisions, recalls, f1s = [], [], []
        eval_rows = []
        if full_rows and 'label' in full_rows[0] and full_rows[0].get('label') not in (None, ''):
            if 'is_test' in full_rows[0]:
                eval_rows = [r for r in full_rows if safe_int(r.get('is_test')) == 1]
            if not eval_rows:
                eval_rows = [r for r in full_rows if r.get('label') not in (None, '')]
        if eval_rows:
            y_prob = [safe_float(r.get('purchase_intent_prob')) for r in eval_rows]
            y_true = [safe_int(r.get('label')) for r in eval_rows]
            pos_count = sum(y_true)
            if pos_count == 0 or pos_count == len(y_true):
                thresholds_vals = []
            else:
                for th in thresholds_vals:
                    pred_tmp = [1 if p >= th else 0 for p in y_prob]
                    tp = sum(1 for t, p in zip(y_true, pred_tmp) if t == 1 and p == 1)
                    fp = sum(1 for t, p in zip(y_true, pred_tmp) if t == 0 and p == 1)
                    fn = sum(1 for t, p in zip(y_true, pred_tmp) if t == 1 and p == 0)
                    prec = tp / (tp + fp) if (tp + fp) else 0.0
                    rec = tp / (tp + fn) if (tp + fn) else 0.0
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
                    precisions.append(round(prec, 4))
                    recalls.append(round(rec, 4))
                    f1s.append(round(f1, 4))
        else:
            thresholds_vals = []

        # 3) Top30 vs 全体特征雷达（结果 CSV 无特征列时从 MySQL 取）
        radar_features = ['browse_cnt', 'click_cnt', 'cart_cnt', 'fav_cnt', 'total_pay', 'avg_dur']
        radar_data = None
        try:
            sample_keys = list(full_rows[0].keys()) if full_rows else []
            if all(k in sample_keys for k in radar_features):
                top30 = sorted(full_rows, key=lambda r: safe_float(r.get('purchase_intent_prob')), reverse=True)[:30]
                feat_all = {f: [safe_float(r.get(f)) for r in full_rows] for f in radar_features}
                feat_top = {f: [safe_float(r.get(f)) for r in top30] for f in radar_features}
            else:
                feat_all, feat_top = None, None
                conn = get_mysql_connection()
                with conn.cursor() as cursor:
                    cursor.execute('''SELECT user_id, COALESCE(hist_browse_cnt,0) AS browse_cnt,
                        COALESCE(hist_click_cnt,0) AS click_cnt, COALESCE(hist_cart_cnt,0) AS cart_cnt,
                        COALESCE(hist_fav_cnt,0) AS fav_cnt, COALESCE(order_total_pay,0) AS total_pay,
                        COALESCE(hist_avg_dur,0) AS avg_dur FROM user_model_features''')
                    ms_rows = cursor.fetchall()
                conn.close()
                if ms_rows:
                    prob_map = {str(r.get('user_id')): safe_float(r.get('purchase_intent_prob')) for r in full_rows}
                    for r in ms_rows:
                        r['_prob'] = prob_map.get(str(r.get('user_id')), 0)
                    top30 = sorted(ms_rows, key=lambda r: r['_prob'], reverse=True)[:30]
                    feat_all = {f: [safe_float(r.get(f)) for r in ms_rows] for f in radar_features}
                    feat_top = {f: [safe_float(r.get(f)) for r in top30] for f in radar_features}
            if feat_all and feat_top:
                norm_all, norm_top = [], []
                for f in radar_features:
                    series_all = feat_all[f]
                    if not series_all:
                        norm_all.append(0)
                        norm_top.append(0)
                        continue
                    mn, mx = min(series_all), max(series_all)
                    rng = mx - mn if mx > mn else 1.0
                    avg_a = sum(series_all) / len(series_all)
                    avg_t = sum(feat_top[f]) / len(feat_top[f]) if feat_top[f] else avg_a
                    norm_all.append(round((avg_a - mn) / rng, 4))
                    norm_top.append(round((avg_t - mn) / rng, 4))
                radar_data = {
                    'indicators': [{'name': n, 'max': 1} for n in
                                   ('浏览数', '点击数', '加购数', '收藏数', '支付金额', '停留时长')],
                    'all_users': norm_all,
                    'top_users': norm_top,
                }
        except Exception:
            radar_data = None

        # 4) 地域聚集 TOP10（基于前 50 条预测结果）
        province_counter = {}
        for row in top50_rows:
            province = row.get('province') or '未知'
            province_counter[province] = province_counter.get(province, 0) + 1

        return jsonify({
            'success': True,
            'summary': {'total': total, 'high': high, 'low': low, 'avg_prob': avg_prob,
                        'max_prob': max_prob, 'min_prob': min_prob, 'intent_ratio': intent_ratio},
            'intent_distribution': [{'name': '有意向', 'value': high}, {'name': '无意向', 'value': low}],
            'threshold_curve': {'thresholds': thresholds_vals, 'precision': precisions, 'recall': recalls,
                                'f1': f1s, 'current_threshold': 0.50, 'sample_size': len(eval_rows)},
            'radar': radar_data,
            'province_top': [{'name': k, 'value': v} for k, v in
                             sorted(province_counter.items(), key=lambda x: x[1], reverse=True)[:10]],
        })
    except Exception as e:
        return jsonify({'success': False, 'message': 'Prediction visualization error: {}'.format(str(e))})


# ============================================================
# 流水线 / 训练 / 预测 / 评估：统一注册 run + status 接口
# ============================================================
MODULES = {
    'pipeline': ('data_pipeline.py', 'Running data pipeline (CSV -> HDFS -> Hive -> MySQL)',
                 'Pipeline started.', 'No pipeline runs yet.'),
    'train': ('train_model.py', 'Training logistic regression model', 'Training started.', 'No training runs yet.'),
    'predict': ('predict_model.py', 'Running model prediction', 'Prediction started.', 'No prediction runs yet.'),
    'evaluate': ('evaluate_model.py', 'Running model evaluation', 'Evaluation started.', 'No evaluation runs yet.'),
}


def register_module_routes():
    for name, (script, desc, started, idle) in MODULES.items():
        def run_view(script=script, name=name, desc=desc, started=started):
            task_id = create_task(name, desc)
            threading.Thread(target=run_script_background, args=(script, task_id), daemon=True).start()
            return jsonify({'success': True, 'task_id': task_id, 'message': started})

        def status_view(name=name, idle=idle):
            with tasks_lock:
                tasks = [t for t in tasks_store.values() if t['type'] == name]
            if tasks:
                return jsonify({'success': True, 'status': max(tasks, key=lambda x: x['start_time'])})
            return jsonify({'success': True, 'status': {'status': 'idle', 'message': idle}})

        app.add_url_rule('/api/{}/run'.format(name), endpoint='run_{}'.format(name),
                         view_func=run_view, methods=['POST'])
        app.add_url_rule('/api/{}/status'.format(name), endpoint='{}_status'.format(name),
                         view_func=status_view, methods=['GET'])


register_module_routes()


@app.route('/api/evaluate/metrics', methods=['GET'])
def evaluate_metrics():
    rows, error = read_csv_file(os.path.join(PROJECT_DIR, 'model_evaluation_metrics.csv'), limit=100)
    if error:
        return jsonify({'success': False, 'message': error}), 404
    return jsonify({'success': True, 'data': rows})


@app.route('/api/evaluate/chart', methods=['GET'])
def evaluate_chart():
    filepath = os.path.join(PROJECT_DIR, 'model_evaluation_charts.png')
    if os.path.exists(filepath):
        return send_file(filepath, mimetype='image/png')
    return jsonify({'success': False, 'message': 'Chart file not found.'}), 404


@app.route('/api/tasks', methods=['GET'])
def list_tasks():
    with tasks_lock:
        all_tasks = sorted(tasks_store.values(), key=lambda x: x['start_time'], reverse=True)
    return jsonify({'success': True, 'tasks': all_tasks})


@app.route('/api/tasks/<task_id>', methods=['GET'])
def get_task(task_id):
    with tasks_lock:
        task = tasks_store.get(task_id)
    if task:
        return jsonify({'success': True, 'task': task})
    return jsonify({'success': False, 'message': 'Task not found.'}), 404


if __name__ == '__main__':
    # debug 由环境变量控制，生产环境务必关闭（debug 模式会暴露 Werkzeug 调试器，可执行任意代码）
    debug = os.getenv('FLASK_DEBUG', '0') == '1'
    app.run(host='0.0.0.0', port=5000, debug=debug, threaded=True)
