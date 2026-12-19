# 单一乘积基的联合读出验证

2026-12-18 · Track 1 · 审后独立模拟 · 本地设计，未做外部预注册

本目录不修改原文。PLAN.md 记录新读出生成前的分析方案。setup.json 保存生成代码、方案、原始清单与 192 份选择文件的哈希。原始评估电路、先导、确认输入、比较基准、随机化符号均沿用已评估设计。这是同一数据上的配对扩展和独立代码验证，无全新电路外推。结果不包含硬件数据。

## 复现

完整压缩包中包含 base、selection、paths、audit 和 results。使用 64 位 CPython 3.13.2，依赖版本见 base/decision/requirements.txt。请解压至短路径，保持文件字节不变。先在包根运行下列命令，随后在工作副本中操作。

~~~text
python -B verify_package.py
python -B summarise.py
python -B verify_numbers.py
python -B audit_states.py 192 --force
~~~

如需全量再生，另建空目录，复制 PLAN.md、simulate.py、summarise.py、verify_numbers.py、audit_states.py 和 base 目录。也可复制 prepare.py，运行 python -B prepare.py <原稿分析包路径> 解出相同 base。禁止将原始结果误作新执行，simulate.py run 遇到已生成的 csv 会跳过。首次运行按下列顺序执行。

~~~text
python -B simulate.py setup
python -B simulate.py run
python -B audit_states.py
python -B summarise.py
python -B verify_numbers.py
~~~

READOUT_WORKERS 控制并行进程数，默认 4。建议数值库单线程。不同版本的随机数生成器与底层浮点运算可能影响逐抽复现，核实版本后检查所有原 F 秩。原始数据另有 1,617 项校验值，见 base/SHA256SUMS.txt。

## 物理读出与成本

每输入每臂分配 300 次制备。先导的 15 个基各 20 次。聚焦确认每个输入只选一个乘积基，完整读出共享 300 个六位结果。F 使用一项，J21 对六个单体和十五个双体求自归一化二次和，J63 用全部非空子集。六位直方图和 63 个 Walsh 系数在固定总数下可逆。二次和只是指定的处理统计量。四个新路线各自执行时都只用一个基。不同基的离线潜在结果不会在同一实际路线中合并。

首个兼容基按原 S1 固定顺序选择。Energy 保留同一个首选观测量，在所有包含它的原有基中，用先导标准化差异平方和选定一个基。真实偏差只在评估中用于配对及分层。每个先导后独立确认。旧 F 只模拟了奇偶值，新代码从锁定的种子重建其二项成功次数，然后按每个奇偶层内的条件多项分布抽取完整六位直方图。两臂和各输入各自抽样。记录的直方图不是旧实验实测的六位串。每个种子选择六个匹配试验、三种先导长度和不同基做独立回放。示例在 paths/*.npz，其余保留每个路径的摘要及完整再生种子。

## 结果索引

- results/bounds.csv 中 mean 为模拟上界的估计值，不可部署。upper6 每类六个设计单独校正。upper12 是两个首基替换动作共十二项的主判断。upper36 覆盖四个替换类与两个扩展类的 36 项，不含既有 original。lower48 在本表无推断用途，执行规则的下限应查看 actions.csv。
- results/actions.csv 中 rate、null 是变化任务检出率和未变化任务拒绝率，delta_Q120 是相对全样本的增益，lo、hi 为点态区间，lower48 仅用于八条新增执行规则。delta_original 是固定新动作相对 F 或切换规则相对原切换的改善。switch 表示收到原结构警报用 Q，其他任务用相应聚焦检验。
- results/loss.csv、integer.csv、reversals.csv 计算固定切换规则的损失分解。L、C、D 分别为留出成本、选择成本与两者之差。电路判别按整数拒绝次数比较。invariant 只指原所选单项严格不变，不能据此认为整个基都不变。
- results/settings.csv 给出选择基发生变化的比例与有效设置数。per_circuit.csv 支持按整条电路配对重采样。
- audit_summary.csv 为独立 Qiskit 验证。每行 ranks 是三种长度的确认路径数，selections 是选择记录数，histogram_checks 按互异设置计数。results/verified.json 对应第二套独立整数复算。
- 所有速率按百分数给出。差值、上下限及其区间除特指未变化任务拒绝率外均以百分点给出。只对方案声明的比较组给出组内同时覆盖，未保证跨组联合覆盖。

## 额外对照与解释

CONTROL_PLAN.md 是看到主验证后才固定的配对比较。此组结果属于探索性诊断。controls.py 在原有 15 个基上重演广覆盖数据，验证旧 Q120 和 Q 的检验秩不变。对每个基，枚举与之匹配的 63 个非恒等 Pauli 量。其在多个基中出现时合并所有命中，汇总得到 763 个不同的量。Qwide 与 Q120 使用完全相同的制备次数、基和六位测量记录。Qwide 包含更高阶量，检验方式仍为自归一化二次和。

随机选基对照 R 对每个试验从 15 个乘积基中独立等概率抽取一个，R21 和 R63 在与 J 相同的输入对上使用相同的 300 次制备，检验及确认样本量一致。R 的选基不看先导。固定随机方案 fixed21 与 fixed63 使用所有 120 对输入，每对也只用同一个随机基，无需先导。其设置数为 240，低于先导方案。用两个 R 对照可以区分“已经留出先导后，选基是否有价值”和“从零开始，先导是否值得采集”。没有对随机设置按收益筛选。

controls.py 使用行 Gram 矩阵计算随机化二次统计量，以节约计算。verify_controls.py 使用 Qiskit、独立枚举和直接坐标公式核对。control_stats.py 生成统计量，paired_check.py 另从整数拒绝次数复算。目录 controls 记录全部匹配路径，audit_wide 存逐电路核验结果。

~~~text
python -B controls.py
python -B verify_controls.py --force
python -B control_stats.py
python -B paired_check.py
~~~

重新生成时使用新目录并保留 simulate.py 的主验证输出，复制 CONTROL_PLAN.md、controls.py、verify_controls.py、control_stats.py、paired_check.py。controls.py 只生成缺失的结果，CONTROL_WORKERS 默认为 5。只需重核区间时，后两步足够。独立读出回放另需 audit_states.py。报告脚本 report.py 使用 pandas、ReportLab、PyMuPDF、Pillow、Poppler 与 Windows 微软雅黑字体，仅用于排版。

- results/comparator_rates.csv 的 full 为 Qwide 全样本，wide 为 Qwide 确认样本，rand21 与 rand63 为留出先导后随机基，fixed21 与 fixed63 为不留先导的随机基。原 Q120 与 Q 只用体阶 1 和 2。
- results/comparison.csv 每行是 rule 减 reference 的检出率差。lo、hi 为点态 95% 区间。lower12、upper12 等为显式指定比较族大小时的单侧参考限，不代表文件中所有比较共同覆盖。报告的 post hoc 24 项下限对应四条固定聚焦规则各六个设计相对同一对照的比较，控制各对照内的多重性。另保留点态区间。
- results/wide_bounds.csv 的基准均为全样本 Qwide。broad 为选择器的广覆盖确认动作，Q 表示原 Q，wide 表示 763 项 Qwide。set 的命名与主结果一致。这里的区间不应与预先声明的主分析混合。
