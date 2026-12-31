# 实验依据与结论边界

[写作梳理](README.md) · [章节大纲](outline.md) · [补实验索引](../../experiments/results/utility/release_audit/README.md)

以下按论文要回答的问题整理。参数误差、激活误差上限均为 **1/500**。通过、验真、加速分别对应候选、证明和计时，三种计数分开报告。

## 1. 双误差改变了什么选择？（P3.3.2）

[逐轮原始表](../../experiments/results/utility/ablation/rounds.csv) · [汇总](../../experiments/results/utility/ablation/summary.csv) · [统计检验](../../experiments/results/utility/ablation/tests.csv) · [窗口](../../experiments/results/utility/ablation/windows.csv) · [搜索实现](../../experiments/utility/ablation/study.py)

TinyStories-1M 的 12 个未筛选种子 33201–33212 各 4 轮，客户端数依次为 4、11、4、11。每轮核对最后一个注意力层的 `out_proj` 与 `v_proj`。两个投影各自的两项误差均达标才算通过一轮。下表中的单项达标按轮统计。

| 选择规则 | 两项通过 | 仅参数达标 | 仅激活达标 | 两项均未达标 | 平均 KL | 平均绝对 NLL 差 |
|---|---:|---:|---:|---:|---:|---:|
| 分别平均因子 | 0/48 | 28 | 0 | 20 | 1.504e-3 | 0.006101 |\n| 参数优先，秩 8 | 42/48 | 5 | 0 | 1 | 1.572e-5 | 0.0004081 |
| 激活优先，秩 8 | 43/48 | 0 | 5 | 0 | **2.875e-6** | **0.0001099** |
| 联合选择，秩 8 | 47/48 | 0 | 0 | 1 | 5.720e-6 | 0.0002472 |
| 联合选择，自适应 | **48/48** | 0 | 0 | 0 | 5.603e-6 | 0.0002496 |

- **固定秩的贡献。** 相对参数优先和激活优先，秩 8 联合选择通过的轮数分别净增 5 和 4。只看自适应最终通过率，会混淆换候选和增加秩的作用。
- **唯一升秩案例。** [33209 第一轮](../../experiments/results/utility/ablation/33209.json) 的 `v_proj` 在秩 8 时两项误差为 0.00204628、0.00204500，秩 9 时为 0.00102674、0.00080034。下一轮回到 8。[整数谱下界及独立复核](../../experiments/results/utility/release_audit/rank_recheck.json)排除所有秩不高于 8 的实数解，故该例最小可行秩为 9。
- **模型效用。** KL 方向为精确参照分布到候选分布。失败候选也纳入评价。先按种子平均四轮，再做双侧配对符号检验并对四项预设比较做 Holm 校正。固定秩联合选择相对参数优先的 KL 和绝对 NLL 差分别在 12/12、10/12 个种子更低，校正后 $p$ 为 0.00195、0.03857。相对激活优先，两项均为 0/12 个种子更低。检验只针对效用。
- **限制。** 只有自适应候选推进训练，其余结果是相同输入上的单步反事实。各种子共用 64 个校准窗口及另外 64 个测试窗口。不能据此比较四种策略各自训练到收敛的表现。

**排序口径。** 同一候选池按两项误差最大值精确择优，自然会保留池内已有的合格解。表中的通过数只作描述。[已重放五档搜索深度](../../experiments/results/utility/release_audit/depth.csv)，浮点和整数排序在 1,440 个比较中选中同一编码。仅端点联合选择通过 44 轮，另加 3、7、15 或 31 次二分均通过 47 轮。[新增单元测试](../../experiments/utility/ablation/test_study.py)仅用于检查数值边界。

**后续的等权因子平均对照。** [同输入重放](../../experiments/results/utility/factor_mean/summary.csv)的 48 轮中，28 轮仅激活超限，20 轮两项超限。96 个投影里只有 1 个输出投影通过。最终 Q16 舍入未改变任一单项判定。该结果只比较运算次序，不能推断 FLAGuard 的协议性能。

### 同轮交叉核对

图 1a 固定种子 33201 的第一轮。图 1b 使用全部 192 行记录，每轮保留 4 条规则。对每条规则定义 $s=\max(\text{max\_p},\text{max\_a})$，其中两列已经分别对两个投影取最大值。每轮绘制一个点，横轴取 $\min(s_{\mathrm{param}},s_{\mathrm{act}})$，纵轴取 $s_{\mathrm{dual}}$，两轴都除以 1/500。此处取较小值只用于事后比较，不在两个投影上拼接不同的单项规则。自适应结果有 47 轮与联合选择重合，剩余一轮用箭头和方块标出。判定仍以逐投影整数检查为准。

将 [rounds.csv](../../experiments/results/utility/ablation/rounds.csv) 按种子和轮次配对。两种固定秩单项规则均通过 41 轮，仅参数优先通过 1 轮，仅激活优先通过 2 轮，均未通过 4 轮。这里的“通过”始终要求两项同时达标。下表在逐投影 JSON 中定位最后这 4 轮，属于事后描述性分析。

| 种子 | 轮次 | 两种规则均未通过的投影 | 联合选择通过时的秩 |
|---|---:|---|---:|
| [33201](../../experiments/results/utility/ablation/33201.json) | 1 | out_proj | 8 |
| [33203](../../experiments/results/utility/ablation/33203.json) | 1 | v_proj | 8 |
| [33209](../../experiments/results/utility/ablation/33209.json) | 1 | v_proj | 9 |
| [33209](../../experiments/results/utility/ablation/33209.json) | 2 | v_proj | 8 |

## 2. 这些候选进入真实证明后能否验真？（P3.3.3）

[逐证明索引](../../experiments/results/utility/verified/proofs.csv) · [逐链摘要](../../experiments/results/utility/verified/chains.csv) · [计时](../../experiments/results/utility/verified/summary.csv) · [公开复验方式](../../experiments/utility/verified/README.md) · [负例](../../experiments/utility/verified/negative.py)

复用上一节的 12 条轨迹并重放训练。每轮生成两份 BN254 Groth16 证明，两个投影均验真才安装更新。归档记录为 **96/96** 份通过，并在独立进程中完成序列化后的复验。两个进程使用同一套 gnark 实现。

| 客户端 | 电路，容量均为 9 | 份数 | 约束数 | FFT 域大小 | 平均生成 | 平均验证 |
|---:|---|---:|---:|---:|---:|---:|
| 4 | 共享 Gram | 48 | 373,689 | 524,288 | 5.001 s | 3.423 ms |
| 11 | Dense | 48 | 954,769 | 1,048,576 | 11.436 s | 3.277 ms |

两组共编译 6.785 秒、Setup 224.317 秒、生成 789.008 秒、首次正确验证 0.322 秒。平均验证 **3.350 ms/份**。单份序列化证明 196 B、公开输入 76 B，未计密钥、完整授权元数据和 JSON。生成与验证时间不含训练、进程通信、序列化、复验及负例。

- 秩变化记录为 94 次 8→8、1 次 [8→9](../../experiments/results/utility/verified/33209-1.json)、1 次 [9→8](../../experiments/results/utility/verified/33209-2.json)。容量与实际秩分列。电路没有证明所选秩最小。
- [归档报告](../../experiments/results/utility/verified/README.md)记录错误轮次状态、错误度量承诺、错误验证密钥和替换同轮另一投影的候选摘要各遭拒绝 96 次。
- 这组实验的客户端数与后端同时变化。比较后端速度使用下一节相同输入的对照。数值消融与证明重放共享相同的 48 轮，不能合并成 96 个不同训练轮次。

## 3. 宽度增大后，保留低秩结构能省多少？（P3.3.4）

[模型与数据说明](../../experiments/results/utility/transfer/README.md) · [输入配对](../../experiments/results/utility/transfer/pairs.csv) · [计时](../../experiments/results/utility/transfer/timing.csv) · [汇总](../../experiments/results/utility/transfer/summary.csv)

固定两个等权客户端、秩 2。每个模型 3 个 LoRA 种子，每种子 2 轮、每轮 2 个投影。每个投影对同一输入各跑一次 Dense 和共享 Gram，共 48 对、96 份证明。下表先在每个种子内累计 4 份证明的生成时间，秒数取三个种子的算术均值，加速倍数取三个种子各自 **Dense 总时间 / Gram 总时间** 的几何均值。

| 基座 | 宽度 | Dense 秒/种子 | 共享 Gram 秒/种子 | 生成加速 | Gram 更快 |
|---|---:|---:|---:|---:|---:|
| GPT-Neo TinyStories-1M | 64 | 11.68 | 6.04 | 1.96× | 12/12 |
| 字节模型 b64 | 64 | 12.93 | 8.48 | 1.54× | 12/12 |
| 字节模型 b128 | 128 | 29.69 | 12.76 | 2.33× | 12/12 |
| 字节模型 b256 | 256 | 95.59 | 22.21 | 4.27× | 12/12 |

宽度趋势只比较同架构的三个字节模型。每个宽度只训练一个基座，各自从头训练 256 步。最大的 b256 约 1,276 万参数。三次 LoRA 初始化不能替代多次独立预训练。该组误差远低于阈值，不能推算边界附近的升秩需求。b256 的单份平均验证时间为 Dense 4.90 ms、Gram 5.43 ms，生成加速不能直接当作验证加速。

## 4. 共享 Gram 在哪里失去优势？（P3.3.5，阶段性）

[网格](../../experiments/results/utility/boundary/grid.csv) · [分批实测](../../experiments/results/utility/boundary/measured.csv) · [来源与中断记录](../../experiments/results/utility/boundary/README.md) · [汇总程序](../../experiments/utility/boundary/report.py)

三种宽度 × 三种秩 × 四种客户端数。36 组均有结构扫描，35 组有双路径真实计时，其中 27 组新增、8 组历史复用。剔除旧跨机记录，使用同机复测数据后有 **35 组**可报告时间比。新增合成输入与历史训练输入分批保留。宽度 64、128、256 中秩 2 且客户端数为 2 的三个历史点来自上一节的字节模型，不能重复计为新增实验。

为便于看出交叉，表中使用 $\rho=\operatorname{median}(t_{\mathrm{Gram}})/\operatorname{median}(t_{\mathrm{Dense}})$。**越小越有利于 Gram**。与上一节的加速倍数方向、归并方式均不同。H 代表历史复用，S 代表分臂串行计时，其他数值来自新增交替计时。

| 宽度 | 秩 | 2 客户端 | 4 客户端 | 8 客户端 | 16 客户端 |
|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 0.645 H | 0.722 | 0.817 | 0.856 |
| 64 | 4 | 0.605 H | 0.813 | 0.838 H | 0.990 H |
| 64 | 8 | 0.791 | 0.895 | 0.990 H | **1.128** |
| 128 | 2 | 0.457 H | 0.453 | 0.457 | 0.575 |
| 128 | 4 | 0.510 H | 0.627 | 0.558 | 0.816 |
| 128 | 8 | 0.534 | 0.683 | 0.670 S | 0.888 S |
| 256 | 2 | 0.201 H | 0.333 | 0.260 | 0.394 S |
| 256 | 4 | 0.288 | 0.301 | 0.514 S | 0.337 S |
| 256 | 8 | 0.343 S | 0.390 S | 0.392 S | 缺 Dense |

按 0.95 至 1.05 的描述性区间，有 32 组 Gram 领先、2 组接近、1 组 Dense 领先。不同形状不构成按真实工作负载采样的分布。分臂计时可能受先后顺序和负载影响。

### 图 2b 取数与解读

只取宽度 64、秩 8、同一形状内两路径交替测量的 `paired-*.csv`。去掉每条路径第 0 次预热，保留四对正式计时。同一形状的其他历史批次不混入。

| 客户端（链接到原始记录） | Dense 中位数 s | Gram 中位数 s | 时间比 | Gram 更快的次数 |
|---|---:|---:|---:|---:|
| [2](../../experiments/results/utility/boundary/paired-64-8-2.csv) | 3.155 | 2.496 | 0.7909 | 4/4 |
| [4](../../experiments/results/utility/boundary/paired-64-8-4.csv) | 5.175 | 4.632 | 0.8951 | 4/4 |
| [10，补测](../../experiments/results/utility/boundary/paired-64-8-10.csv) | 8.865 | 8.855 | 0.9989 | 1/4 |
| [11，补测](../../experiments/results/utility/boundary/paired-64-8-11.csv) | 10.235 | 13.077 | 1.2777 | 0/4 |
| [16](../../experiments/results/utility/boundary/paired-64-8-16.csv) | 13.322 | 15.024 | 1.1278 | 0/4 |

10 客户端时两组中位数只差约 10 ms，逐对比较却只有一次 Gram 更快。11 客户端时，Gram 域由 $2^{20}$ 升至 $2^{21}$，Dense 仍为 $2^{20}$。16 客户端时二者同为 $2^{21}$，Dense 仍更快。可将 10 到 11 描述为这组补测从近似持平到 Dense 领先的变化，不能推断普适的整数切换点或单一成因。

### 共享右侧 Gram 单独节省了什么

[原始计时](../../experiments/results/utility/joint_scale.csv) · [历史汇总](../../experiments/results/utility/joint_scale_summary.csv) · [电路开关与顺序](../../proof/activation_scale_test.go)

宽度 64、容量 4、客户端 2 的历史点在相同因子打包方式下，同时保留 `separate` 与 `shared`。去掉每臂 `trial=0`，分别取 4 次正式计时的中位数。该点与网格复用的历史配置重合，不能增加网格计数。

| Gram 算法 | R1CS 约束 | FFT 域 | 生成中位数（ms） | 验证中位数（ms） |
|---|---:|---:|---:|---:|
| 分别构建 | 91,453 | 131,072 | 567.07 | 1.46 |
| 共享右侧 | 86,461 | 131,072 | 562.51 | 1.42 |

这里 $k=12$，去掉的乘法数为 $64\times12\times13/2=4{,}992$，与实测约束差一致。两臂生成中位数相差 4.55 ms（用原始精度计算），不能将 Dense 对共享 Gram 的整体加速归因于这一步。另见[四组三臂复测](../../experiments/results/utility/release_audit/three/summary.csv)。每组三臂各 6 次正式计时，顺序平衡。64 × 4 × 2 的新批次分别构建与共享为 0.702 s 和 0.712 s，与旧批次方向相反。64 × 8 × 10 共享使 FFT 域缩小一级，配对时间比中位数为 1.351。增加至 11 个客户端后共享与分别构建同域，比值为 1.066，Dense 在六次配对中均快于共享。

### 同机复测进度

- [128 × 8 × 16 同机复测](../../experiments/results/utility/boundary/repeats/local128-replay01/)先 Dense 后共享 Gram。排除预热，四轮生成中位数为 19.050 s 与 16.910 s，验证为 1.959 ms 与 1.485 ms，四轮均由共享 Gram 领先。未混用原跨机计时。
- 256 × 8 × 16 只有[共享 Gram 记录](../../experiments/results/utility/boundary/prove-256-8-16-shared.json)。Dense 遭 SIGKILL，不能用约束数估算替代实测或将缺测记为落败。
- 按[同机串行复测说明](../../experiments/utility/boundary/README.md)另存新批次，复测后再更新本表及图 2。网格外补测不增加主网格分母。

## 5. 哪些实验适合附录？

| 材料 | 可写入的结果 | 不能省略的限制 |
|---|---|---|
| [P3.3.1 历史选路复核](../../experiments/results/utility/paper/contrasts.csv) | FFT 选路相对固定 Gram 的生成节省 22.61%，校正后 $p=0.03125$。相对 Dense 为 7.98%，校正后 $p=0.28906$。 | [8 条轨迹中更换过 3 个初始化](../../experiments/results/utility/paper/README.md)，与未筛选样本隔离。整链耗时另报。 |
| [容量摊销复核](../../experiments/results/utility/paper/README.md) | SVD 轨迹部署容量 9/10，在重复负载的 240 轮估算中节省 5.22%。双误差重构轨迹的 8/9 方案反而增加 7.51% 成本。 | 12 轮负载复制 20 次的推算，未实跑 240 轮。两种轨迹不能直接作算法优劣对照。 |
| [P3.2.28 负载漂移](../../experiments/results/utility/tail/README.md) | 稳健策略平均 Regret 0.61%、最大 7.16%。 | 合成工作负载。5,000 次重采样中联合达标率 82.12%，低于预设 95%，联合验收未通过。 |

## 6. 补充验证

- [同轮对照与分布偏移](../../experiments/results/utility/release_audit/README.md)显示，原轨迹中不更新或零更新均为 0/48 轮通过。宽度实验却有一轮原样下发也满足双约束。新故事、WikiText-2 两域均由激活优先获得更小的平均预测偏差。
- [接收端](../../experiments/results/utility/release_audit/delivery.csv)逐轮读取 9,240 字节双投影文件，48 轮通过，另有 192 次错误文件拒绝。复验旧证明 192 份，替换状态或度量共拒绝 384 次，不能把这些复验计为新增证明。

- [独立种子](../../experiments/results/utility/release_audit/fresh_summary.csv)中两步组固定秩联合通过 37/48，四步组为 0/48。自适应两组均通过 48/48，只做数值比较。压力组有 26 轮的输入或输出秩超出原证明容量。
- [Pythia-1B](../../experiments/results/utility/release_audit/wide/) 只训练最后一层注意力输出投影的秩 2 适配器，在完整 2048 × 2048 投影上生成一份共享 Gram 证明，10.23 s 生成，首次验证 2.00 ms。仅单投影，未做同形状 Dense 配对。

## 7. 交稿前的核对项

- [x] [英文主稿](../main.tex)表 1 引用聚合、压缩与验证论文，按研究对象区分比较范围。
- [x] §III–V 和附录 A 对照[授权](../../proof/aggregation_error.go)、[校准承诺](../../proof/activation_commit.go)与[双误差电路](../../proof/activation.go)给出已测形状的整数范围和条件性正确性论证。
- [x] 对照[闭环代码](../../experiments/utility/verified/loop.py)复建训练及证明依赖，核对输入与 192 份已存证明。[补充记录](../../experiments/results/utility/release_audit/README.md)给出环境、执行次序与复验结果。三臂内存按进程高水位报告，大模型按子进程集合高水位报告。
- [ ] 补齐最后一组同机数据后，检查新的批次来源与排除条件，更新图 2、正文 §VII-D 和写作梳理。当前[实验日志](../../experiments/results/utility/boundary/LOG.md)保留中断记录。

[图 1](figures/motivation.py) 和 [图 2](figures/boundary.py) 可从仓库根目录分别执行 `python paper/writing/figures/motivation.py` 和 `python paper/writing/figures/boundary.py` 重建。两者通过 Matplotlib 直接导出 SVG、PDF，只读取已有 CSV。详见[编译和制图说明](../README.md)。
