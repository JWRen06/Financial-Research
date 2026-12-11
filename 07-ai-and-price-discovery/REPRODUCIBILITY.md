# 复现指南

从本专题目录运行以下命令。建议使用 Python 3.12，并在独立环境中安装依赖。各论文源码可在 `源码` 下用支持中文字体的 XeLaTeX 编译。

```sh
python -m pip install -r requirements.txt
python 源码/replicate.py
python 源码/replicate.py --staged-disclosure
python 源码/replicate.py --trading-bound
python 源码/audit_trading_cost.py
python 源码/audit_minimum_order.py
python 源码/audit_execution_timing_game.py
python 源码/audit_execution_rate_friction.py
```

前两项对应跨资产价格发现的合成检查，交易收益上界对应接下来的三项，最后两项对应策略拥挤论文的执行模型。默认的 `replicate.py` 会在 `源码` 下重新生成部分图表，建议在副本运行。此版修复了默认入口中命令行参数组与情景函数重名的问题，计算逻辑沿用原实现。

## 经验研究

- 策略拥挤论文的因子搜索使用 [Open Source Asset Pricing](https://www.openassetpricing.com/) 的 2026.10 版月度多空收益和信号说明。使用 `python 源码/audit_factor_search.py <收益文件> <信号说明.csv> --crowding`。时点修订对照使用原稿注明的 2024.08 和 2024.10 版。ETF、13F 和管理期货对照使用原稿列出的发行人及公开披露快照。各程序的 `--help` 列出对应的输入参数。
- 预测与仓位论文的基础样本来自 [Binance 公共行情归档](https://data.binance.vision/)。运行 `python 量化预训练实证/run_study.py --download --data <月度行情缓存目录> --forward --allocation --output <输出.json>` 可下载该入口所需的公开月包。日期覆盖和冻结网络复核使用同一缓存目录，在 `量化预训练实证` 下运行 `audit_coverage_execution.py` 和 `audit_frozen_increment.py`，并按各自 `--help` 提供冻结输入。2026 年后续月份、六个留出资产及保证金复核另需与论文口径一致的历史快照。
- 本仓库保留程序、论文相关的汇总结果和[本地归档指纹](数据/归档指纹.json)。第三方原始快照未随仓库分发，其中部分需要从原来源取得对应日期的版本，完整经验重跑依赖这些输入。汇总结果有助于核对论文，不能替代原始输入。
