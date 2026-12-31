# zkFedLoRA 后续工作

分支 `p335-boundary` · [换机日志](experiments/results/utility/boundary/LOG.md) · [论文 PDF](paper/zkFedLoRA.pdf) · [LaTeX 主稿](paper/main.tex) · [实验依据](paper/writing/evidence.md)

**归档快照**　以下计数来自已提交的记录，换机复测由实验端继续。以 [7903964](https://github.com/NIkok0/zkFedLoRA/tree/7903964e47659a762cd856a5e7d42b4a9d14ab11) 为基线，P3.3.5 已求解 36/36 组，35 组有双路径计时。加入[同机复测](experiments/results/utility/boundary/repeats/local128-replay01/)后，35 组均可同机比较。参数误差和激活误差上限始终各为 **1/500**。所有实验串行执行，保留失败和超限记录。

[补实验执行说明](experiments/utility/release_audit/README.md) · [因子平均实测](experiments/results/utility/factor_mean/summary.csv) · [公开复验日志](experiments/results/utility/release_audit/public.json)

**本轮结果**　见[实测索引](experiments/results/utility/release_audit/README.md)。只在 A 的最后一组补齐且从 GitHub 拉回复核后，才能报告 36 组全部计时完成。下列清单保留每项的设计、验收口径及可选扩展。

| 顺序 | 待回答的问题 | 完成后更新 |
|---|---|---|
| P0 · A | 最后一组大形状能否同机比完？ | 图 2、§VII-D |
| P0 · B | 原样下发、零更新或简单聚合也能通过吗？ | 表 3、§VII-A、§VIII |
| P0 · C | 秩 8 失败源于搜索、舍入，还是秩预算？ | §IV-A/B、§VII-A |
| P0 · D | 参数约束在校准分布外有何价值？ | 命题 1、§VII-A |
| P1 · E | 共享 Gram 本身省多少？ | §IV-C、§VII-D |
| P1 · F | 能否独立复验并验收到实际文件？ | §V、§VII-B、附录 B |
| P1 · G | 结论能否推广到独立种子和更长轨迹？ | §VI–VIII |
| P1 · H | 真实大模型的哪些投影能够证明？ | §VII-C、§VIII |

**统一记录**　每个新批次单独建目录，保存提交号、配置与种子清单、机器与软件版本、执行次序和摘要。按轮或按臂原子落盘，复跑先核对清单，保留超限、超时、内存不足和缺失原因。每批备份原始 JSON/CSV、汇总与复算脚本，推送前同步远端。只提交允许公开的摘要和指标，私有因子、原文、盐与证明密钥留在本机。

## P0 · A　换机补齐 P3.3.5

- [x] 拉取最新分支，核对 [grid.csv](experiments/results/utility/boundary/grid.csv) 和 [measured.csv](experiments/results/utility/boundary/measured.csv)。检查已有进程和容器内存上限，跳过远端已补齐的配置。建议预留 32 GiB 可用内存。
- [x] **128 × 8 × 16** 同机复测已完成。保留跨机记录，新批次生成中位数 19.050 s 与 16.910 s。
- [ ] 再跑 **256 × 8 × 16**。旧记录仅有共享 Gram，Dense 曾达到 13,202 MiB 存活堆。保留旧数据，在新机同批重测两条路径。

从仓库根目录执行。环境准备、批次命名与恢复方法见[服务器说明](experiments/utility/boundary/README.md)。同机同参数沿用批次名，换机或更换二进制时用新名。

```bash
set -e
D=experiments/utility/boundary
export GOMAXPROCS=4 GOGC=100
unset SCALE_SCREEN SCALE_ABLATE SCALE_HOLDOUT
python3 -u "$D/server.py" server256-01 256,8,16
python3 "$D/report.py"
```

- [ ] 每条路径预热 1 次、正式测量 4 次。每臂验真后备份 `experiments/results/utility/boundary/repeats/<批次名>/` 的清单和 JSON，成对后同步两份 CSV。推送前核对远端，不强推。拉回确认 `grid comparable 36`，复核原始记录、历史复用与新增组数、生成和验证开销。

## P0 · B　同一批更新的数值基线与阈值有效性

分别平均因子后得到的适配器，有多少轮超出相对乘积均值的双误差上限？

- [x] 按[训练重放流程](experiments/utility/verified/loop.py)恢复种子 33201–33212 的 48 轮更新。核对客户端因子、窗口和度量摘要。原始因子需本地重算，公开摘要不能还原因子。
- [x] 参照 [factor_average](zkfedlora/aggregation/tinystories_aggregation_loop.py) 新增等权因子平均基线。记录 Q16 舍入、每层实际输入秩与输出秩，单列秩 9 的情况。对照 [P3.3.2](experiments/utility/ablation/README.md) 的参数优先、激活优先、联合选择和自适应选择，保持原轨迹不变。见[独立入口与运行说明](experiments/utility/factor_mean/README.md)。代码与单元测试已完成，真实重放见上一项。
- [x] 完成 48 轮重放并核对[五份汇总表](experiments/utility/factor_mean/README.md#完整输出)。以客户端量化因子乘积的均值为参照。逐投影保存两项误差，逐轮统计双通过、单项超限、两项超限。失败候选也计算留出集 KL 与绝对 NLL 差。输出逐轮 CSV、按种子配对汇总和可复算脚本，另存目录。
- [x] 在表注标明这是 [FLAGuard](https://doi.org/10.1109/TMC.2025.3641570) 聚合规则的数值对照。
- [x] 另表加入上一轮适配器 $Y_0$、零矩阵、直接截断 SVD 后舍入（$w=0$）、仅校准加权 SVD 后舍入（$w=1$）。端点各取一个候选，与从 17 次搜索中按单项择优分列。所有方法共享同轮 $T,G$、量化规则和窗口，区分实际秩与容量。沿用原自适应轨迹，失败对照也测效用。
- [x] 对 P3.3.2 的 96 个投影和 [P3.3.4](experiments/utility/transfer/README.md) 的 48 个不同投影各做一次不更新与零更新检查，后者两个证明后端只计一次。报告 $\|T\|_F$、$\|T-Y_0\|_F$、两项绝对误差及相对这两个范数的比例，分母为零记 NA 并列数量。逐投影、逐轮统计通过率及与自适应方案同过、只过一方、同败的数量。单列原样下发也能通过的轮次，不能仅从归档 `update_norm` 判定激活项。
- [ ] **可选协议复现**　只有要比较跨协议开销时才单独复现 FLAGuard，涵盖 IGSCC、同态哈希、矩阵掩蔽和两阶段检查，按各自的信任假设报告开销。

[同轮基线](experiments/results/utility/release_audit/matched.csv)中，因子平均、零更新与保持原样均为 0/48。另在[跨宽度对照](experiments/results/utility/release_audit/transfer_movement.csv)中，b128 的 33401 第 2 轮原样下发也可通过，需在讨论中保留。

## P0 · C　固定秩、有限搜索与量化诊断

- [x] [候选搜索](experiments/utility/ablation/numerics.py)增加 `ranking="integer"` 选项。原重放默认 `legacy`。单测覆盖两条误差浮点显示相同但整数判定相反的情况。
- [x] 在 B 的 48 轮上并排重放两种排序，比较每个投影各规则的候选摘要、整数分子、双通过标记及重试秩。分母和度量按投影固定，完全相等时保留先出现者。若选择有差异，逐项列出，单独归档并区分受影响轨迹，保留历史表。
- [x] 对固定的秩 8 输入比较仅端点、增加 3、7、15、31 个二分中点。记录权重、去重前后数量、截断处奇异值间距、尾能量、候选与下界的差距、舍入前后误差、引理 2 余量、通过翻转和搜索时间。记录同秩改选与实际升秩各自解决的轮次，禁止用更深搜索回填预设结果。
- [x] 重点复核 [33209 第 1 轮 v_proj](experiments/results/utility/ablation/33209.json)。用原始 Q16 乘积和量化度量重建 $T,G$。任一权重若有严格向外取整的尾能量下界大于 $(1/500)^2$，保存权重、误差区间与独立复核脚本。否则继续查找秩 8 的整数可行候选，含奇异值并列时的子空间选择。只接受三类结论：有可复核下界排除、找到通过的 Q16 候选、证据不足。普通浮点 SVD 不能证明无解。

[深度重放](experiments/results/utility/release_audit/depth.csv)的 1,440 次排序对照全部一致。只用端点联合选择通过 44 轮，增加 3 个中点后为 47 轮。33209 第 1 轮价值投影的[严格下界](experiments/results/utility/release_audit/rank_recheck.json)独立复核通过。该投影最小可行秩为 9，电路只证明输出合格。

## P0 · D　校准分布变化与留出效用

- [x] 预先划分同域新窗口和异域文本，按故事或文档去重并固定样本量、分词与长度。冻结原有客户端、候选和已授权 $G$，新窗口不得用于重新校准、选秩或调阈值。
- [x] 用参照模型提取每层共同输入，按迹 $d$ 归一化得到留出二阶矩 $H$。报告到 $(1-w)I+wG$ 的谱范数距离或有标注的上界、$\ell_H(E)$、命题 1 的上界与松紧程度。按域、投影和种子列均值及最坏值。上界只对双通过者检查，不能把不同模型各自的隐藏状态代入同输入命题。
- [x] 对原四条规则和 B 的对照分别测端到端 KL、绝对 NLL 差，包含失败候选。单列激活优先预测更好但参数超限的轮次。若分布偏移下无效用优势，保留结果，只主张层级误差保证。

每域 61 个窗口。[预测偏差](experiments/results/utility/release_audit/utility.csv)两域均由激活优先取得更小均值。[偏移上界](experiments/results/utility/release_audit/shift.csv)覆盖实测，但较松。保留负结果。

## P1 · E　分解低秩表示与 Gram 复用的成本

- [x] 复核[已有单点](experiments/results/utility/joint_scale.csv)。64 × 4 × 2 的独立 Gram 与共享 Gram 相差 4,992 条约束，FFT 域相同。四次正式计时只能做描述。
- [x] 用[三条路径](proof/activation_scale_test.go)比较 Dense、分别构建两次 Gram、共享 Gram。固定同一见证、授权输入、范围检查及打包方式，每条路径用对应密钥。覆盖宽层小秩、64 × 8 × 10 和 11 的交叉附近、FFT 域相同与不同的组。先编译检查，再确定可行清单。`bits` 是额外的打包对照，分开汇总。
- [x] 预热后按预设种子随机平衡三臂顺序，单机串行、同见证配对。分别记录约束、FFT、编译、Setup、生成、首次验证、峰值内存和证明大小。核对独立减共享的乘法数 $mk(k+1)/2$，单列约束实测差。报告两组对比的逐对时间比、中位数和不确定区间。历史数据只作参照。

[四形状三臂配对](experiments/results/utility/release_audit/three/summary.csv)已完成。每组 6 次正式配对，另有预热。64 × 8 × 10 时 Dense 与共享 Gram 近乎持平，64 × 8 × 11 时 6 次均由 Dense 领先。共享和分别计算的约束差均符合推导。

## P1 · F　公开复验与真实接收端

- [x] 在干净环境串行复验[多轮证明](experiments/utility/verified/README.md)与[宽度实验](experiments/utility/transfer/README.md)各 96 份公开证明。独立固定验证密钥指纹和预期记录，保留正例、替换负例与复验日志。公开复验和持有训练资产时的因子重建分开报告。
- [x] 独立接收进程读取实际下发的 Q16 因子，重算候选与授权摘要，检查投影顺序、前序记录和度量。增加文件不一致、旧轮次、缺一投影、填充不符的拒绝测试。两份都通过才安装，失败时检查状态保持不变。分列接收字节、解析、摘要、验真及整轮耗时，区分单机模拟和独立授权。

[文件记录](experiments/results/utility/release_audit/delivery.csv)含 48 个正例和 192 个拒绝测试。平均整轮 36.88 ms，包含本地通信与内置负例。

## P1 · G　未筛选种子与多轮外推

- [x] 预先冻结独立种子、未用训练文本与留出集、每组样本量和停止规则。代表性随机组与高异质性或更多本地步数的压力组分开。报告所有初始化、首个失败轮、同秩恢复数、升秩次数及分母、终止率。按种子给出配对差与区间，失败后未执行的轮次记缺失，不能筛掉失败种子。
- [ ] 若要声称长期训练收益，让各策略分别推进自身状态，预先约定超限时停止或回退，报告完成率、最终效用和累计成本。与共享轨迹上的单步对照分表。独立预训练重复和 LoRA 初始化重复分开，多重比较预先分组校正。

[两组新种子](experiments/results/utility/release_audit/fresh_summary.csv)各 12/12 条轨迹完成。两步和四步的固定秩联合选择分别通过 37、0 轮，自适应各通过 48 轮。四步组 26 轮的输入或输出秩超过容量 9。若要扩展真实证明覆盖，需预先授权更大容量并单独复验。这批数值试验未新增证明。

## P1 · H　十亿参数模型上的真实 LoRA 更新与证明

- [x] 选定可用的 1B 级或更大模型，冻结模型版本、数据划分、投影、秩、客户端数、种子和本地步数。建议先用两个客户端、秩 2、单投影做预检。若资源允许，再用 Llama-3-8B、Dolly 15K 和 Alpaca 对齐 FLAGuard 的模型与数据设置。
- [x] 先记录真实投影形状并检查[电路限制](proof/activation.go)。当前双误差电路要求方阵、宽度为 64 至 512 的二次幂。对超出范围的层，先扩展形状支持并复核整数范围、约束规模和峰值内存。此次记录训练与全部子进程高水位，不单列证明进程峰值。分块时需证明全层两项误差，单块结果单列。
- [x] [Pythia-1B](experiments/results/utility/release_audit/wide/) 已完成一个 2048 × 2048 真实投影。两客户端、秩 2、单轮，一次通过。临时独立构建只支持该形状的共享 Gram，已生成并复验，生成 10.231 s、首次验证 1.996 ms。
- [ ] 如需报告 1B 同形状加速比，换到足以承载 Dense 的工作机，按[配对实验](experiments/utility/transfer/README.md)分别生成并复验 Dense 和共享 Gram 证明。分列训练、搜索、编译、Setup、生成、验证、峰值内存和字节数。分别说明模型规模、LoRA 训练范围、已证明的投影和仅做数值检查的投影。

## P2　论文与复现

- [x] 对照 FLAGuard 图 2、算法 3–4、定理 1 和 §V，更新引言与相关工作表。区分因子聚合完整性、验证数据压缩、发布适配器的近似误差，以及服务器能否看到客户端因子。见[中英文稿对照](paper/writing/README.md#三相关工作与-flaguard-对照)。不引用跨协议加速数字。
- [x] 在[LaTeX 主稿 §III–IV](paper/main.tex)推导因子平均与舍入偏差、输入二阶矩偏移界、实数域秩可行性和乘法数交叉点，区分量化搜索结果与最小秩证明。
- [x] 补入有限次搜索的值界与候选差距、Q16 舍入余量、整数排序和共享 Gram 的增量乘法数。§V 单列验收条件和安全假设，§VIII 明确不更新也可能通过的条件。
- [x] 按目前 35 组同机数据重建[图 2](paper/writing/figures/boundary.py)，同步[证据表](paper/writing/evidence.md)、[中文稿](paper/writing/README.md)及英文摘要和 §VII–VIII。保留单次升秩、激活优先的效用优势、Dense 领先配置及所有缺测说明。
