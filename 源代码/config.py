# -*- coding: utf-8 -*-
"""统一配置：数据库连接信息通过环境变量注入，避免明文硬编码。

用法（Linux/Mac）：
    export MYSQL_HOST=localhost MYSQL_USER=root MYSQL_PASSWORD=你的密码
Windows（PowerShell）：
    $env:MYSQL_PASSWORD="你的密码"
未设置时回退到默认值，便于本地开发。
"""
import os

MYSQL_CONFIG = {
    'host': os.getenv('MYSQL_HOST', 'localhost'),
    'port': int(os.getenv('MYSQL_PORT', '3306')),
    'user': os.getenv('MYSQL_USER', 'root'),
    'password': os.getenv('MYSQL_PASSWORD', '123456'),
    'charset': 'utf8mb4',
}

MYSQL_DATABASE = os.getenv('MYSQL_DATABASE', 'ecommerce_result')
