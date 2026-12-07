"""Build a Chinese reading guide from actual SQL query results."""
from pathlib import Path
import html,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/sql_pipeline'
escape=html.escape
flow=pd.read_csv(OUT/'cohort_flow.csv')
groups=pd.DataFrame({
 'Session 分组':['前五分钟已完成购买','前五分钟没买，之后购买','整个 session 没记录购买'],
 '数量':flow.sessions.map(lambda n:f'{n:,}'),
 '占全部 session':flow.share_percent.map(lambda n:f'{n:.4f}%'),
 '描述性分析':['保留','保留','保留'],
 '五分钟后购买模型':['排除：结果已经发生','保留：y=1 正例','保留：y=0 负例']})
metrics=pd.read_csv(OUT/'sql_model_test_metrics.csv')
valid=json.loads((OUT/'validation.json').read_text())
def code(s):return '<pre><code>'+escape(s.strip())+'</code></pre>'
parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>从真实事件表到购买分析的 SQL 流程</title>
<style>body{font:17px/1.8 system-ui,-apple-system,"PingFang SC",sans-serif;background:#f5f7fa;color:#1c2d3c;margin:0}main{max-width:1050px;margin:30px auto;background:white;padding:35px;border-radius:12px}h1{font-size:29px;line-height:1.4}h2{font-size:23px;margin-top:30px}h3{font-size:19px}table{border-collapse:collapse;width:100%;font-size:15px}th,td{padding:10px;border:1px solid #dce3ec;text-align:left}th{background:#edf2f7}pre{padding:18px;background:#142635;color:#e8f1fa;overflow:auto;line-height:1.5;font-size:14px;border-radius:7px}code{font-size:14px}.callout{padding:16px 20px;background:#eef5ff;border-left:4px solid #3975b8}.note{color:#526475;font-size:15px}.scroll{overflow:auto}li{margin:7px 0}a{color:#215e9e}details{border:1px solid #dce3ec;padding:12px;margin:12px 0}summary{cursor:pointer;font-weight:600}@media print{body{background:white}main{padding:0;margin:0}pre{white-space:pre-wrap}}</style>
<main><h1>从真实事件表到购买分析的 SQL 流程</h1>
<p><b>你的理解是对的：要研究购买概率，就必须同时观察买了和没买的情况。</b>如果删除所有未购买者，剩下的数据人人都买了，便无法估计“会不会买”，也失去了对照。</p>
<div class="callout"><b>不删除未来没买的人。只在“五分钟后购买”这个特定预测问题中，排除前五分钟已经买了的人。</b><br>购买在这里指 <code>buy_comp</code>，不是加购物车，也不是 <code>buy_start</code>。</div>
<h2>1. 先明确三组人，以及每个问题的分母</h2>''',groups.to_html(index=False,border=0),'''
<p>全样本共有 <b>263,787</b> 个清洗后 session，其中 <b>1,337</b> 个至少完成过一次购买。五分钟预测分析保留后两组，共 <b>262,852</b> 个：402 个正例和 262,450 个负例。它们不是 402 个“有用的人”和其他“没用的人”；这两组正是模型要比较的对象。</p>
<p class="note">早期购买组后来也可能再次购买；只要前五分钟买过，就归入第一组，避免重复计数。负例表示“同 session 没记录到购买”，不表示这个人永远不买。短 session 暂时保留为观测负例，已有 notebook 另做持续活动人群的敏感性检查。</p>
<h2>2. 从数据库基础搭起来</h2>
<div class="callout"><code>raw_events → clean_events → session_bounds → early_events → session_features</code><br>然后分成：<code>descriptive_sessions</code>（全部）与 <code>prediction_sessions</code>（前五分钟未购买）。<br>最后：<code>model_input</code>（允许进入模型的输入列）→ Logistic Regression。</div>
<table><thead><tr><th>对象</th><th>一行是什么</th><th>做什么</th></tr></thead><tbody>
<tr><td>raw_events</td><td>源文件的一条事件</td><td>保留 source_file、source_row、user_id、session_id、时间、行为、商品和属性。</td></tr>
<tr><td>clean_events</td><td>清洗后的一条事件</td><td>检查截断用户、缺失字段、精确重复事件和属性。</td></tr>
<tr><td>session_bounds</td><td>一个 user/session pair</td><td>最早记录、最后记录、首次购买；这是审计与标签来源。</td></tr>
<tr><td>early_events</td><td>session 前 300 秒内的一条事件</td><td>所有模型行为、价格和类别特征只能从这里计算。</td></tr>
<tr><td>session_features</td><td>一个 session</td><td>连接早期特征和购买标签，保留三组 session。</td></tr>
<tr><td>model_input</td><td>一个五分钟未购买的 session</td><td>同时含 y=0/y=1；未来记录只决定 y，不能进入 X。</td></tr></tbody></table>
<p>原始事件表的 <code>(user_id,session_id)</code> 可以重复；汇总表为这个 pair 建立唯一索引。<code>session_id</code> 沿用 MerRec 的字段，不根据第一次 view 重新划分。起点是同 session 最早一条记录，不等于真实上线时间。</p>
<h2>3. 最值得先看懂的 SQL</h2><h3>A. 算出每个 session 的计时起点</h3>''',code('''SELECT user_id, session_id,
       MIN(event_us) AS start_us,
       MIN(CASE WHEN event_id = 'buy_comp' THEN event_us END) AS first_purchase_us
FROM clean_events
GROUP BY user_id, session_id;'''),'''
<p>一条 interaction 不再是一条样本；聚合后，一个 session 才是一条样本。实际脚本还保留来源月份并进行月边界检查。</p>
<h3>B. 前五分钟只用来提取输入信息</h3>''',code('''SELECT e.*,
       e.event_us - s.start_us AS elapsed_us
FROM clean_events e
JOIN session_bounds s USING (user_id, session_id)
WHERE e.event_us - s.start_us <= 300000000;'''),'''
<p>这里用整数“微秒”，300,000,000 微秒就是 300 秒。第 300 秒整仍在早期窗口；第 300.000001 秒才属于之后，避免模糊的时间边界。</p>
<h3>C. 保留未购买者，分清 X 和 y</h3>''',code('''-- 正确的模型人群：只排除已经买过的人。
SELECT *, later_purchase AS target
FROM session_features
WHERE early_purchase = 0;

-- 看看模型里的正例和负例：两组都必须存在。
SELECT target, COUNT(*) AS sessions
FROM prediction_sessions
GROUP BY target;
-- target=0: 262450
-- target=1:    402'''),'''
<p><code>WHERE target=1</code> 可以用于单独查看购买案例，但不能拿筛完之后的表作为唯一训练数据。</p>
<h3>D. 看早期浏览类别的原始购买率</h3>''',code('''SELECT category,
       COUNT(*) AS sessions,
       SUM(target) AS purchases,
       1.0 * SUM(target) / COUNT(*) AS later_purchase_rate
FROM prediction_sessions
GROUP BY category;'''),'''
<p>category 来自<b>前五分钟浏览商品的众数类别</b>，不是最后买到的商品类别；并列时按字母排序，没有 view 时退回早期其他操作的类别。这样没买的人也有类别信息。当前字段把一段多商品浏览概括成一个类别；以后可比较类别占比或多类别编码。</p>
<h2>4. “控制其他变量”不是只加一个 GROUP BY</h2>
<p>比如 Beauty 的原始购买率高，可能是它的用户更常开始 checkout、浏览价格较低，或者购物月份不同。仅比较各类别平均值无法区分这些解释。</p>
<p>SQL 可以先做分层，比如在“都没有早期 checkout”的 session 内比较类别。但这只控制了 checkout 的有无，<b>不能叫作已经控制了全部其他因素</b>。完整文件有这项部分控制的示例查询。</p>
<p>多变量部分接上未加权、正则化的 Logistic Regression：</p>''',code('''y = 是否在五分钟之后、同一个 session 内购买

X = 早期 views / likes / carts / offers / checkouts
  + unique_items / active_seconds
  + log_mean_view_price / price_missing_share
  + category / condition
  + holiday / hour / month / weekday'''),'''
<p>其中 user_id 只用来隔离训练、验证和测试用户；它不是特征。最后时间、首次购买时间、完整 session 总事件数、最终购买商品属性均不进入 X。缺失值处理、标准化和 one-hot 编码只在 fit 用户上学习。</p>
<p>解释类别差异时，复制同一份 test covariates，把 category 分别设为 Beauty、Electronics 等，再平均预测概率。每个类别都使用同样的其他观测变量分布，得到“模型标准化后的购买率”。不常见组合可能涉及外推，稀疏类别应单独警示。</p>
<div class="callout"><b>准确的结论：</b>“在前五分钟未购买的 session 中，控制这些已测变量后，早期类别与随后记录的购买仍存在模型中的关联。”<br><b>不能直接说：</b>“某个类别使用户更容易购买”，或“这个结果适用于所有 session”。</div>
<p>Proposal 的整体问题比这个预测问题更广。所以节假日、整体购买率等描述仍使用全部 session。若要另建“所有 session 的购买概率模型”，必须重新定义输入的观测时点；不能一边用前五分钟内的购买作答案，一边把这期间 checkout 等行为当作全部可提前知道的预测信息。</p>
<h2>5. 实际运行和核对结果</h2>''',f'''<p>本次从 <b>{valid['raw_events']:,}</b> 条真实原始事件构建数据库。SQL 输出与原有 pandas 版本的全部 {valid['retained_sessions']:,} 行 session、购买标签和各模型输入逐行核对通过。SQL 人群同时保留两种购买结果。</p>''','''
<p>另有独立小样例验证：300 秒边界、未来类别不影响早期特征、短 session 负例、无 view 的 fallback、类别众数并列、早晚重复购买、两类标签和边缘用户排除。小样例只用于测试，没有进入真实结果。</p>
<p>SQL 导出的固定 C=1 LR 已实际拟合，并与 notebook 的 C=1 解释模型系数核对，最大差约 3×10⁻¹³。它不是 notebook 中另经 CV 选出 C=0.1 的主预测 LR，所以不要混用二者的性能数字。</p>
<details><summary>查看 SQL 导出模型的实际测试结果</summary>''',metrics.round(4).to_html(index=False,border=0),'''
<p class="note">用户约 64/16/20 划分为 fit/validation/test；本例固定 C=1 用于说明数据到模型的衔接。阈值只在 validation 选择。所有调整率都是依赖模型假设的描述性关联，没有显著性或因果保证。</p></details>
<h2>6. 文件与重跑方法</h2>
<ul><li><a href="sql/01_schema.sql">01_schema.sql</a>：创建原始事件表。</li>
<li><a href="sql/02_build_sessions.sql">02_build_sessions.sql</a>：清洗、聚合、早期特征、标签、两个人群和模型输入。</li>
<li><a href="sql/03_research_queries.sql">03_research_queries.sql</a>：三组人数、月度比例、买/没买特征对比、类别率、分层和节假日率。</li>
<li><a href="outputs/sql_pipeline/controlled_category_test.csv">实际控制变量后的类别结果</a>：同时列出测试集原始率与标准化模型率。</li></ul>''',code('''# 从项目根目录依次执行；无需安装数据库服务器。
.venv/bin/python scripts/build_sql_purchase_database.py
.venv/bin/python scripts/validate_sql_purchase_pipeline.py
.venv/bin/python scripts/fit_sql_purchase_model.py
.venv/bin/python scripts/build_sql_pipeline_guide.py'''),'''
<p>Python 导入脚本只负责 Parquet 读取、微秒时间传输、SQL 执行和结果核对；清洗和特征逻辑在 SQL 文件中。统计回归由 Python/scikit-learn 执行，普通 SQLite 不直接拟合 Logistic Regression。</p>
<p>已生成数据库：<code>outputs/sql_pipeline/purchase_analysis.sqlite</code>（约 1.5 GB，含原始数据和可审计中间表）。可以在 SQLite 客户端直接打开。构建脚本会重建这个派生数据库；原始 Parquet、原 notebook 和原输出不改。整个 outputs 文件夹按项目既有规则不进 Git。</p>
<p class="note">来源：本地固定的 MerRec July–September 2023 shards，路径和 checksum 见 data/manifest.json。SQL 方言为 SQLite；窗口函数和日期语义参见 <a href="https://www.sqlite.org/windowfunctions.html">官方窗口函数文档</a>、<a href="https://www.sqlite.org/lang_datefunc.html">官方日期文档</a>。仍有一个 shard/月、观测不等长、UTC 节假日、完整历史不可保证等限制。</p></main></html>''']
path=ROOT/'SQL_从事件到购买分析说明.html'
path.write_text(''.join(parts))
print(path)
