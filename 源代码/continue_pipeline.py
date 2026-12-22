# -*- coding: utf-8 -*-
"""续跑脚本 - 从第四步 4.4 合并特征开始（前面的步骤已成功时跳过，节约时间）。
直接运行：python continue_pipeline.py
"""
from data_pipeline import export_to_mysql, merge_model_features

if __name__ == '__main__':
    print('=' * 60 + '\n  续跑脚本 - 从 4.4 合并特征 开始\n' + '=' * 60)
    print('\n【4.4】合并所有特征 → 最终建模表\n' + '-' * 40)
    merge_model_features()
    print('\n【第五步】结果导入 MySQL\n' + '-' * 40)
    export_to_mysql()
    print('\n' + '=' * 60 + '\n  全流程执行完成！\n' + '=' * 60)
