# zkFedLoRA 后续工作

分支 `p335-boundary` · [换机日志](experiments/results/utility/boundary/LOG.md) · [论文 PDF](paper/zkFedLoRA.pdf) · [LaTeX 主稿](paper/main.tex) · [实验依据](paper/writing/evidence.md)

**归档快照**　以下计数来自已提交的记录，换机复测由实验端继续。以 [7903964](https://github.com/NIkok0/zkFedLoRA/tree/7903964e47659a762cd856a5e7d42b4a9d14ab11) 为基线，P3.3.5 已求解 36/36 组，35 组有双路径计时，34 组可同机比较。参数误差和激活误差上限始终各为 **1/500**。所有实验串行执行，保留失败和超限记录。

## P0　换机补齐 P3.3.5

- [ ] 拉取最新分支，核对 [grid.csv](experiments/results/utility/boundary/grid.csv) 和 [measured.csv](experiments/results/utility/boundary/measured.csv)。检查已有进程和容器内存上限，跳过远端已补齐的配置。建议预留 32 GiB 可用内存。
- [ ] 先跑 **128 × 8 × 16**。旧记录跨机，最近一次在 Dense 中途手动停止。新批次同机依次测 Dense 和共享 Gram。
- [ ] 再跑 **256 × 8 × 16**。旧记录仅有共享 Gram，Dense 曾达到 13,202 MiB 存活堆。保留旧数据，在新机同批重测两条路径。

从仓库根目录执行。环境准备、批次命名与恢复方法见[服务器说明](experiments/utility/boundary/README.md)。同机同参数沿用批次名，换机或更换二进制时用新名。

```bash
set -e
D=experiments/utility/boundary
export GOMAXPROCS=4 GOGC=100
unset SCALE_SCREEN SCALE_ABLATE SCALE_HOLDOUT
python3 -u "$D/server.py" server128-01 128,8,16
python3 -u "$D/server.py" server256-01 256,8,16
python3 "$D/report.py"
```

- [ ] 每条路径预热 1 次、正式测量 4 次。每臂验真后备份 `experiments/results/utility/boundary/repeats/<批次名>/` 的清单和 JSON，成对后同步两份 CSV。推送前核对远端，不强推。拉回确认 `grid comparable 36`，复核原始记录、历史复用与新增组数、生成和验证开销。

## P1　用相同客户端更新做因子平均对照

分别平均因子后得到的适配器，有多少轮超出相对乘积均值的双误差上限？

- [ ] 按[训练重放流程](experiments/utility/verified/loop.py)恢复种子 33201–33212 的 48 轮更新。核对客户端因子、窗口和度量摘要。原始因子需本地重算，公开摘要不能还原因子。
- [x] 参照 [factor_average](zkfedlora/aggregation/tinystories_aggregation_loop.py) 新增等权因子平均基线。记录 Q16 舍入、每层实际输入秩与输出秩，单列秩 9 的情况。对照 [P3.3.2](experiments/utility/ablation/README.md) 的参数优先、激活优先、联合选择和自适应选择，保持原轨迹不变。见[独立入口与运行说明](experiments/utility/factor_mean/README.md)。代码与单元测试已完成，真实重放见上一项。
- [ ] 完成 48 轮重放并核对[五份汇总表](experiments/utility/factor_mean/README.md#完整输出)。以客户端量化因子乘积的均值为参照。逐投影保存两项误差，逐轮统计双通过、单项超限、两项超限。失败候选也计算留出集 KL 与绝对 NLL 差。输出逐轮 CSV、按种子配对汇总和可复算脚本，另存目录。
- [ ] 在表注标明这是 [FLAGuard](https://doi.org/10.1109/TMC.2025.3641570) 聚合规则的数值对照。
- [ ] **可选**　若要比较协议开销，单独复现 FLAGuard，涵盖 IGSCC、同态哈希、矩阵掩蔽和两阶段检查，按各自的信任假设报告开销。

## P1　十亿参数模型上的真实 LoRA 更新与证明

- [ ] 选定可用的 1B 级或更大模型，冻结模型版本、数据划分、投影、秩、客户端数、种子和本地步数。建议先用两个客户端、秩 2、单投影做预检。若资源允许，再用 Llama-3-8B、Dolly 15K 和 Alpaca 对齐 FLAGuard 的模型与数据设置。
- [ ] 先记录真实投影形状并检查[电路限制](proof/activation.go)。当前双误差电路要求方阵、宽度为 64 至 512 的二次幂。对超出范围的层，先扩展形状支持并复核整数范围、约束规模和峰值内存。分块时需证明全层两项误差，单块结果单列。
- [ ] 用真实更新生成候选，记录超限与升秩。对通过者按[配对实验](experiments/utility/transfer/README.md)分别生成并复验 Dense 和共享 Gram 证明。分列训练、搜索、编译、Setup、生成、验证、峰值内存和字节数。分别说明模型规模、LoRA 训练范围、已证明的投影和仅做数值检查的投影。

## P2　论文与复现

- [x] 对照 FLAGuard 图 2、算法 3–4、定理 1 和 §V，更新引言与相关工作表。区分因子聚合完整性、验证数据压缩、发布适配器的近似误差，以及服务器能否看到客户端因子。见[中英文稿对照](paper/writing/README.md#三相关工作与-flaguard-对照)。不引用跨协议加速数字。
- [x] 在[论文 §3–4](paper/zkFedLoRA.md#3-what-the-recipient-accepts)推导因子平均与舍入偏差、输入二阶矩偏移界、实数域秩可行性和乘法数交叉点，区分量化搜索结果与最小秩证明。
- [ ] 在干净环境复验[多轮证明](experiments/utility/verified/README.md)与[宽度实验](experiments/utility/transfer/README.md)各 96 份公开证明。记录软件版本、硬件、密钥指纹、负例与复验日志。
- [ ] 补测后重建[图 2](paper/writing/figures/boundary.py)，同步[证据表](paper/writing/evidence.md)、[中文稿](paper/writing/README.md)及英文摘要和 §6–7。保留单次升秩、激活优先的效用优势、Dense 领先配置及所有缺测说明。
