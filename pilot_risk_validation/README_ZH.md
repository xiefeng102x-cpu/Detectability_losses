# Track 1 先导风险验证资料包

本目录独立于 QST_SUBMISSION_READY。2026-12-16 的本地锁定模拟，未作外部预注册，未在量子设备上测试。重新训练的 40 个六比特开链电路用于主验证，另外 32 个随机梯形电路用于迁移测试。旧环形电路开发记录只用于方法开发、固定预警阈值和训练对照模型。两个新电路组都未用于拟合或选择规则。每种策略每次试验按两臂共 72,000 次制备核算。模拟同时计算多个潜在分支，实际设备上只执行选中的分支。

## 阅读与复用

- `output/pdf/pilot_risk_ZH.pdf` 是 6 页中文报告，另附 Markdown、HTML。`figures/interactive.html` 可直接在浏览器离线调节预警阈值。手动调节不属于预先锁定的评估。
- `manuscript/main_risk.tex` 和 `manuscript/supplement_risk.tex` 是独立英文插入稿，已在原稿副本中试编译。分别放在主文 §10.2 后、Discussion 前，以及补充材料末尾的 end{document} 前。按本次稿件编号对应 §10.3、图 6 和 S15。编译主文需要 `figures/risk_and_detection.pdf`。附同名 SVG、PNG 和 make_figure.py。原稿摘要、讨论和数据声明没有改动。正式采用时需同步修改原有范围描述，并为新增代码数据提供真实可访问的存档。
- `results/primary.csv` 是三个预设检验。主验证用 lo_adj 和 hi_adj，迁移用 lo95 和 hi95。其余结果按逐项 95% 区间阅读。bootstrap 每次重抽整个电路，保持所有试验、候选动作及配对关系。
- `risk.csv`、`actions.csv`、`strata.csv`、`by_case.csv` 和 `intervals.csv` 均在 results 下。风险表只基于有偏差试验。风险预警与检验报警是两个不同事件。average_precision 是按召回率增量加权的平均精度。matched_pairs 对应给定电路、边和变动条件后，风险标签不同的重复对。
- 结构扰乱、分组收益归因、完美不变标签、阈值扫描、补充零假设与经验临界值均是辅助分析，见 geometry.csv、posthoc*.csv、frontier.csv、extra_null*.csv 和 size_check.csv。union_F_Q80 表示两个动作任一个能检出即计入，使用未来结果，只是样本参照。不要作为可执行检验。geometry_plan.md 在主方案锁定后、检查验证结果前写入，不属于主方案。
- `verification.csv` 和 `masks.csv` 保存独立重建检查。原开发时的代码来自 Track 1 的 5e3e74e 版本，sim.py、vqc.py、prospective.py 和 study 中的开发输入在包内，未导入旧验证标签。

## 数据字典

pilots 下 72 个压缩数组存放成对先导测量的充分汇总，不含完整逐次比特串。每个试验的 sums 形状为两臂 × 40 行 × 153 坐标，除以 hits 即两臂 Pauli 估计量。names 和 gates 给出测量列及末段门序。ids 是打乱顺序的试验标识。主规则的计算函数位于 blind.py，不接收候选矩阵、实际位置、强度或确认数据。主规则无需用不变标签训练，但采用局域扰动假设，阈值取自有偏差的开发混合样本。

`choices.csv` 每行记录一个预先决定，blind 为风险分数，warn_blind 为达到阈值的标志，k 是从零开始的胜出坐标编号。weak 是负峰值的单调变换，prior 和 weighted 是两种对易权重，pilot 和 joint 为使用开发集模拟标签拟合的辅助模型。ledgers 下的结果与 choices 按 id 一对一合并。case 0 是匹配零假设，1 至 5 的顺序见 PLAN.md。edge 是末段有序纠缠门表内从零开始的位置。y=1 为严格结构不变。零假设下恒为 1，所以分类时排除。gap 是算符差矩阵的最大元素绝对值。F、B、Q80、Q120、soft 都存 1 到 1,000 的随机化秩，除以 1,000 得到 p 值。秩不超过 50 记作检出。old_B 标明原 F/B 模型的宽域选择。

## 独立复核

建议在解压副本中执行。计算环境为 CPython 3.13.2，依赖版本见 requirements.txt。verify.py 只读取存档并重建全部决策，其他统计命令会重写副本中对应的汇总表。校验散列时保持原换行。SHA256SUMS.txt 是交付清单，locked.json 和 commit.json 是实验前及确认前的本地检查记录。哈希能验证一致性，不能独立证明历史时间。

```text
python -B verify.py
python -B analysis.py
python -B geometry.py
python -B diagnostic.py
python -B frontier.py
python -B size_check.py
python -B validate.py
python -B audit_masks.py
```

其中 validate.py 需要进程池。它用 Qiskit 重建 2,192 个酉矩阵、检查 13,568 个标签及选点，并对 432 次试验复算五项随机化秩。audit_masks.py 对照 Clifford 传播。若只想重跑统计，前六条即可。print_report.py 另需 Windows Chrome、Playwright、Markdown、PyMuPDF、Poppler 和中文字体。

## 从开发集完整重跑

可在另一个空目录复制本包的所有根目录 Python 脚本、PLAN.md、requirements.txt、interface_template.html、code/ 和 study/。只需再新建空的 results/ 与 figures/，不要复制现有锁定文件、既有试验或汇总表。在该目录运行以下程序，确保系统允许本机 Python 进程池。

```text
python -B design.py
python -B freeze.py
python -B run.py pilot
python -B decide.py
python -B run.py commit
python -B run.py eval
python -B analysis.py
python -B extra_null.py
python -B verify.py
```

再运行上面的辅助分析。额外的零假设使用独立流 62117，主实验使用 62116。训练和重放可能随数值库、处理器和编译器而变化。完整重跑时 verify.py 中的精确计数按此次存档设定，环境不同导致的差异需逐项解释。需要保留原电路角度时，直接使用包内 parameters 与已保存的先导数组执行独立复核。
