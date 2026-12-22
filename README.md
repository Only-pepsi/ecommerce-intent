# 电商用户购买意向预测系统

基于 **Hadoop / Hive / MySQL** 大数据技术栈 + **scikit-learn 逻辑回归**，对电商用户行为数据进行「采集 → 存储 → 特征工程 → 建模 → 预测 → 可视化」的全链路项目。核心目标是：**利用用户近 15 天窗口之外的历史行为与画像数据，预测其在未来窗口内的购买意向（高/低意向二分类）**，并输出可运营的高意向用户名单。

---

## 一、项目概览

| 维度 | 说明 |
| --- | --- |
| 业务目标 | 从海量用户行为中识别「高购买意向」用户，支撑精准营销 / 复购召回 |
| 预测目标 | 二分类：未来 15 天内是否发生加购 / 收藏行为（代理标签） |
| 数据规模 | 6 张表、共 **59,000 行**（用户 5000、订单 15000、行为 30000 等） |
| 技术栈 | Python · Hadoop(HDFS) · Hive · MySQL · Flask · pandas · scikit-learn |
| 模型 | 逻辑回归（L2 正则 C=100，`class_weight='balanced'`，`liblinear`） |
| 特征维度 | **14 维**（人口统计 6 + 消费画像 3 + 历史行为 5） |
| 判定阈值 | **0.5**（精确率 / 召回率平衡的默认阈值） |
| 可视化 | Flask Web 平台，8 个页面、28 个接口 |

---

## 二、系统架构与数据流

```
[CSV 数据源 6 张表]
        │  data_pipeline.py ① 上传
        ▼
   [HDFS]  /user/hadoop/ecommerce/<table>
        │  ② 建外部表
        ▼
   [Hive]  ecommerce_db（6 张外部表）
        │  ③ 预处理 + 特征工程（4 张临时表 → 1 张宽表）
        │     tmp_max_time → tmp_labels / tmp_bh_features / tmp_order_features
        ▼
   [Hive]  user_model_features（21 列建模宽表）
        │  ④ INSERT OVERWRITE LOCAL DIRECTORY → LOAD DATA INTO MySQL
        ▼
   [MySQL] ecommerce_result.user_model_features
        │  ⑤ train_model.py / evaluate_model.py / predict_model.py
        ▼
   [模型产物] model_lr.pkl + 评估指标 CSV + 预测名单 CSV + 评估三联图 PNG
        │  ⑥ app.py（Flask 8 页面 28 接口）
        ▼
   [可视化] 数据预览 / 特征分布 / 模型评估 / 高意向用户名单
```

**模块划分**

| 文件 | 职责 |
| --- | --- |
| `data_pipeline.py` | 全流程 ETL：CSV → HDFS → Hive 建表 → 特征工程 → MySQL |
| `model_common.py` | 公共模块：`FEATURE_COLS` / 列名映射 / 缺失填充 / 类别编码 |
| `train_model.py` | 训练：MySQL 读数据 → 预处理 → 逻辑回归 → 保存 `model_lr.pkl` |
| `evaluate_model.py` | 评估：指标计算 + ROC/混淆矩阵/PR 三联图 + 指标 CSV |
| `predict_model.py` | 预测：全量打分 → 高意向名单 CSV |
| `local_pipeline.py` | **本地端到端复现脚本**：不依赖 Hadoop/Hive，用 pandas 等价复现特征工程并真实训练，产出可复现指标（一键复现结果） |
| `app.py` | Flask Web 平台（8 页面、28 接口） |
| `config.py` | 统一配置：MySQL 连接信息通过环境变量注入，避免明文硬编码 |

---

## 三、数据说明

### 3.1 数据表（共 6 张，59,000 行）

| 表 | 行数 | 关键字段 |
| --- | --- | --- |
| `users` | 5,000 | 年龄 / 性别 / 省市 / 余额 / 信用分 / 会员等级 |
| `user_features` | 5,000 | 累计消费 / 下单数 / 行为计数 / 消费等级等画像快照 |
| `user_behaviors` | 30,000 | 浏览 / 点击 / 加购 / 收藏 四类行为 + 时长 |
| `orders` | 15,000 | 订单状态 / 金额 / 支付方式 / 评价 |
| `products` | 2,000 | 类目 / 品牌 / 价格 / 销量 |
| `product_features` | 2,000 | 商品转化率 / 好评率 / 热度分等 |

### 3.2 数据口径与时间窗口

本项目使用教学用模拟数据集（6 张表、59,000 行，字段结构对齐真实电商业务表），已完成基础数据质量处理：

- 省份 / 城市对应关系校验（20 省 84 市一致）；
- 行为 / 订单时间字段统一为 `YYYY-MM-DD HH:MM:SS.ffffff`，以最大行为时间为基准计算 `days_before`；
- 标签与特征严格按 15 天窗口切分（见 4.1）。

> 说明：数据集为教学模拟数据，指标用于验证「全链路 + 建模方法」的有效性，不代表线上真实业务效果。

---

## 四、核心方案与亮点

### 4.1 时间窗口切分纪律（防标签泄漏）

这是本项目最重要的工程纪律：

| 数据 | 时间口径 | 用途 |
| --- | --- | --- |
| 标签 `label` | `days_before <= 15`（近 15 天加购/收藏） | 预测目标 |
| 历史行为特征 `hist_*` | `days_before > 15`（窗口外） | 特征，绝不含未来信息 |
| 订单特征 `order_cnt / order_total_pay` | `days_before > 15`（窗口外） | 特征，同样隔离未来 |
| 画像快照 `user_features` | 由窗口外行为/订单派生 | 特征 |

> 关键教训：`user_features` 中的 `cart_count`/`favorite_count` 是**全时段累计值**，与标签共享同一时间窗口，若直接入模会因 `cart_count == 历史加购 + 近期加购` 恒成立而导致 AUC 虚高（实测 1.0）。因此特征只保留窗口外的 `hist_cart_cnt`（映射为特征 `cart_cnt`），才是「用过去预测未来」。

### 4.2 代理标签（Proxy Label）

原始数据没有显式的「是否购买」字段，采用弱监督思路：**近 15 天出现「加购」或「收藏」行为 → 高购买意向（label=1）**。这符合电商常识——加购/收藏是购买意愿最直接的先兆信号。

### 4.3 特征工程（14 维）

| 类别 | 特征 | 说明 |
| --- | --- | --- |
| 人口统计（6） | `age, gender, province, city, account_balance, credit_score` | 用户基本属性 + 财务画像 |
| 消费画像（3） | `total_spent, completed_orders, order_cnt` | 累计消费 / 完成订单 / 下单频次（均窗口外） |
| 历史行为（5） | `browse_cnt, click_cnt, cart_cnt, fav_cnt, avg_dur` | 窗口外浏览/点击/加购/收藏计数 + 平均停留时长 |

- **类别编码**：`gender/province/city` 用 `LabelEncoder`，训练时 `fit_transform`，预测时用保存的 encoder `transform`（避免映射不一致）。
- **缺失填充**：数值特征 `fillna(0)`（LEFT JOIN 后无行为/订单的用户记 0）。
- **标准化**：`StandardScaler` 仅用训练集 `fit`，再 `transform` 测试集与全量（避免数据穿越）。

### 4.4 类别不平衡处理

正样本（高意向）占比约 19.5%。处理方式：

1. **`class_weight='balanced'`**：让少数类在损失函数中获得更高权重；
2. **`stratify=y`**：训练/测试切分时按标签分层，保证分布一致；
3. **主评估指标用 AUC**：Accuracy 在类别不平衡下会失真，AUC 对阈值不敏感、更稳健。

---

## 五、模型与评估指标

**模型**：逻辑回归（可解释性强，每个特征权重含义明确），`C=100, class_weight='balanced', solver='liblinear', max_iter=1000`，`random_state=42`，测试集占比 30%。

**本地实测指标（`local_pipeline.py` 可一键复现，阈值 0.5）**：

| 指标 | 数值 |
| --- | --- |
| Accuracy | **68.7%** |
| Precision | 33.9% |
| Recall | 64.0% |
| F1 | 44.3% |
| **AUC** | **75.3%** |
| 5 折交叉验证 F1 | 47.5% ± 2.5% |

> 说明：类别不平衡场景下，Precision 偏低、Recall 偏高的组合是「宁可多召回潜在客户」的合理业务取舍；AUC 0.75 说明模型确实从窗口外特征中学到了真实信号（而非泄漏），这是本项目可信度的关键。

**产物文件**（`local_pipeline.py` 运行后生成）：
- `model_lr.pkl` —— 模型 + 标准化器 + 特征列 + 编码器
- `model_evaluation_metrics.csv` —— 指标表
- `model_test_all_user_result.csv` —— 全量用户意向概率、高意向标记、真实标签 `label` 与测试集标记 `is_test`（按概率降序；Web 端阈值-指标曲线只取 `is_test=1` 的 1500 人，与评估口径一致）
- `model_evaluation_charts.png` —— ROC + 混淆矩阵 + PR 曲线三联图
- `user_model_features.csv` —— 21 列建模宽表

---

## 六、快速开始

### 6.1 环境要求

- Python 3.6+（Hive 集群侧）/ 3.8+（本地复现侧）
- 依赖：`pandas`、`numpy`、`scikit-learn`、`pymysql`、`flask`、`matplotlib`、`seaborn`
- 大数据集群侧：CentOS 7 + Hadoop(HDFS) + Hive + MySQL

```bash
# 在项目根目录执行（依赖清单见 requirements.txt）
pip install -r requirements.txt
```

### 6.2 本地端到端复现（推荐，无需 Hadoop/Hive）

```bash
cd 源代码

# 一键复现：特征工程 → 训练 → 预测 → 评估 → 生成全部产物
python local_pipeline.py
```

运行后即可得到上文全部指标与产物文件，每个数字都可复现。

### 6.3 大数据全流程（需集群环境）

```bash
# 注入 MySQL 密码（避免明文）
export MYSQL_HOST=localhost MYSQL_USER=root MYSQL_PASSWORD=你的密码

# ① 数据全流程：CSV → HDFS → Hive → 特征工程 → MySQL
python data_pipeline.py

# ② 训练
python train_model.py

# ③ 评估
python evaluate_model.py

# ④ 全量预测
python predict_model.py

# ⑤ 启动 Web 平台
python app.py
# 浏览器访问 http://localhost:5000
```

---

## 七、目录结构

```
.
├── README.md                        # 本文件
├── requirements.txt                 # Python 依赖
├── 数据源/                          # 6 张 CSV 原始数据
└── 源代码/
    ├── config.py                    # 统一配置（环境变量注入）
    ├── data_pipeline.py             # ETL 全流程（CSV→HDFS→Hive→MySQL）
    ├── model_common.py              # 公共特征/预处理模块
    ├── train_model.py               # 训练
    ├── evaluate_model.py            # 评估
    ├── predict_model.py             # 预测
    ├── local_pipeline.py            # 本地端到端复现（核心复现脚本）
    ├── app.py                       # Flask Web 平台
    ├── templates/index.html         # 前端单页（8 页面）
    ├── static/css/style.css         # 样式
    ├── ecommerce-report/            # 项目报告页（HTML）
    └── *.csv / *.pkl / *.png        # 运行产物
```

数据源位于仓库根目录的 `数据源/`（6 张 CSV）。

---

## 八、常见问题速览

**Q1：数据是教学模拟数据，指标还有参考价值吗？**
模拟数据保留了真实电商业务表的字段结构与用户行为的时间先后关系，14 维特征、时间窗口切分、类别编码与标准化等处理流程与真实场景一致。指标（AUC 75.3%）用于验证「HDFS → Hive → MySQL → 建模 → 可视化」全链路与建模方法的有效性，不代表线上真实转化效果。

**Q2：怎么防止标签泄漏？**
严格时间窗口切分：特征只取 `days_before > 15` 的窗口外数据，标签只取近 15 天，从源头杜绝「用未来预测未来」。

**Q3：类别不平衡下为什么 AUC 比 Accuracy 更可靠？**
Accuracy 会被多数类主导；AUC 衡量的是排序能力（正样本排在负样本前面的概率），对阈值不敏感，更适合不平衡场景。

**Q4：为什么用逻辑回归而不是复杂模型？**
业务场景可解释性优先（能讲清每个特征权重），且数据量（5000 用户）下逻辑回归足够稳健，避免过拟合。

> 更完整的讲解见 `源代码/ecommerce-report/ecommerce-report.html`。

---

## 九、已知局限

1. 标签为「加购/收藏」的代理标签，非真实「付款购买」，与实际转化存在语义差异；
2. 逻辑回归对特征交互的建模能力有限，可后续尝试 GBDT / 特征交叉；
3. `data_pipeline.py` 依赖完整 Hadoop/Hive 集群，本地无法直接跑通（故提供 `local_pipeline.py` 等价复现）。
