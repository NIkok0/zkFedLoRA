# P3.1 聚合误差与模型效用

实验只做数值评估。关注给定相同客户端更新时，哪种误差更能预测候选相对精确聚合的偏离，以及选择候选后真实标签损失有何变化。

## 复验

仓库根目录下，使用 NumPy 即可从[原始观测](../results/utility/observations.csv)复算表格。

```bash
out=$(mktemp -d)
cp experiments/results/utility/{config.json,observations.csv} "$out/"
python experiments/utility/analyze.py "$out"
for f in "$out"/*; do diff "experiments/results/utility/$(basename "$f")" "$f"; done
```

重跑训练时，ROOT 指向包含 tiny-stories-1m 子目录的目录。该子目录需包含本地 Hugging Face 模型、tokenizer 和 TinyStoriesV2-GPT4-valid.txt。沿用[原窗口及文件摘要](../results/tinystories_alignment_long_horizon/)，版本与划分见 [config.json](../results/utility/config.json)。使用 Bash，输出目录由脚本新建。

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/utility/validate.py "$ROOT"
out=$(mktemp -d)/p31
python experiments/utility/run.py "$ROOT" "$out"
python experiments/utility/analyze.py "$out"
```

validate.py 在首个种子的第一轮取 4 个窗口，校对原生因子与矩阵注入的 logits、候选秩、激活误差公式，以及 28 个候选的直接全词表 KL 和交叉熵差。该小样本只用于数值校验。

## 设计

- 12 个种子，每轮 4 个客户端各训练 2 步，联合更新 GPT-Neo 最后一层的两个投影，宽度 64、秩 4。第二轮统一从第一轮因子平均结果出发。每个种子、轮次和投影构成一组。比较时仅替换一个投影，另一个使用精确聚合。这里不衡量各策略独立多轮训练的累积效果。
- 以客户端 Q16 因子乘积的稠密均值为精确参考。令 E 为候选矩阵减参考矩阵，采用行向量输入。参数误差为 Frobenius 范数，激活误差为 tr(EᵀCE)，其中 C = XᵀX/N，X 为精确模型在校准窗口上的投影输入。另评估 C 的对角近似及保留前 8 个特征方向、其余特征值取尾部均值的近似。
- q16 包含因子平均、普通 SVD、非正交对齐 SVD 和三种加权 SVD。加权拟合采用 C 加单位阵乘以 1e-6 × tr(C)/64 的正则项，评分用未正则化的矩阵。先量化两个因子再评分。original 只含前三种。within_bound 只做参数范数约 0.002 的数值筛选，不表示证明通过。
- random 每组构造 8 个连续秩至多 4 的对照，限制在参考矩阵前 4 个右奇异方向张成的子空间，误差范数与因子平均相同。只作方向敏感性检查，不参与选模。原始表中的 within_bound 对这些行也仅表示范数比较。
- 固定随机划分 128 个留出窗口，各 64 个用于校准和测试，每个窗口 8 个预测位置。测试指标为每 token 的 KL(参考‖候选)、ΔNLL = 候选 NLL − 参考 NLL 及其绝对值。KL 衡量分布偏移，绝对值衡量损失变化幅度，带符号值为正表示损失上升。量纲均为 nat。
- [相关性](../results/utility/correlations.csv)按组计算 Spearman，至少需 3 个候选，并列取平均秩，常数列跳过。先在种子内平均，再对种子等权平均。差值也按组配对，95% 区间由 10000 次种子簇 bootstrap 得到，仅反映固定文本下的种子波动。多项探索性比较未作多重校正。
- [逐组选模](../results/utility/selections.csv)只看误差分数，并列按固定方法顺序处理。[决策汇总](../results/utility/decisions.csv)限至少两个可选候选，lower、equal、higher 表示相对参数误差选模的测试指标更低、相同、更高。另有[各方法中位数](../results/utility/methods.csv)、[等范数对照](../results/utility/matched.csv)及[固定方法与轮次后的跨种子相关性](../results/utility/across_seeds.csv)。

## 本次结果

下表每格给出参数误差 / 激活误差与测试指标的平均组内 Spearman 相关系数。按相同客户端更新比较，不跨轮次混排。

| 投影与候选集 | 组数 | KL | ΔNLL 绝对值 | ΔNLL |
|---|---:|---:|---:|---:|
| out_proj 六种 | 24 | −0.733 / 0.940 | −0.367 / 0.467 | −0.198 / 0.093 |
| v_proj 六种 | 24 | −0.640 / 0.960 | −0.440 / 0.526 | 0.002 / 0.083 |
| out_proj 限额内 | 24 | −0.285 / 0.911 | −0.283 / 0.448 | −0.368 / −0.015 |
| v_proj 限额内 | 22 | 0.115 / 0.881 | −0.002 / 0.455 | 0.117 / 0.055 |

限额内，激活相对参数的 KL 相关系数配对差在两个投影分别为 1.195 [0.952, 1.389] 和 0.765 [0.465, 1.006]。按激活误差选模相对按参数误差选模，46 组中 KL 更低 / 相同 / 更高为 43 / 2 / 1，ΔNLL 绝对值为 33 / 2 / 11，带符号 ΔNLL 为 26 / 2 / 18。另有 2 组 v_proj 全部超限。完整激活加权 SVD 仅 7/48 组符合上限，限额内激活选模有 37/46 组选中对角加权 SVD。

候选构造影响结果。仅看原三种方法时，两投影的 KL 相关系数分别为 0.646 / 0.833 和 0.771 / 0.833。等范数随机对照中激活与 KL 的相关系数仅 0.159 和 −0.029，组内最大与最小 KL 之比的中位数仅 1.043 和 1.029。激活误差可用于这些候选的分布保真筛选，尚不足以预测任意等范数扰动或保证真实标签损失下降。

## P3.2.1 参数误差约束下的激活加权聚合

沿用 P3.1 环境、轨迹和划分。逐组对照历史六种方法的参数误差、激活误差和参考 NLL。输出在 [constrained.csv](../results/utility/constrained.csv)，[comparison.csv](../results/utility/comparison.csv) 可只用 NumPy 重算。

```bash
out=$(mktemp -d)/p321
python experiments/utility/constrained.py "$ROOT" "$out"
python experiments/utility/compare.py "$out"
```

在原六种候选之外，令 M = C + α tr(C) I / 64，在 10⁻⁷ 到 10³ 间按对数均匀取 81 个 α。对 M 沿用 P3.1 的微小正则和加权 SVD，将因子量化为 Q16。逐项检查残差乘以 4 × 65536² 后为整数，用整数平方和筛掉超限结果。在剩余候选中选原始 C 下激活误差最小者。choice 为 α 或原方法名。搜索是离散近似，不保证全局最优。rank_floor 为参考矩阵第 5 项起的奇异值平方和开根号，即实数秩至多 4 的最小 Frobenius 误差。

比较表中的 frobenius、activation 分别指 P3.1 限额内按参数、激活误差选择的结果，unbounded_fit 为不限额的完整激活加权 SVD，仅作参考。每行在相同可行组上比较，新值除以旧值后取中位数。带符号的 ΔNLL 只报告差值和分布，不计算比例。区间沿用种子簇 bootstrap，按种子等权计算新减旧的平均变化。使用已在 P3.1 查看过的测试窗口，结果属于配对复验，后续仍需新文本独立验证。

48 组中有 46 组满足 0.002 上限，最大参数误差 0.001999432。两组 v_proj 的连续秩 4 最低误差为 0.002194 和 0.002165，均超限。与 P3.1 限额内激活选择相比，测试 KL 在 out_proj 的 22/24 组和 v_proj 的 21/22 组下降，合并的逐组降幅中位数为 44.1%。代价是 40/46 组参数误差增加，且每组多搜索 81 个候选。仅 26/46 组真实标签 NLL 下降。相比不限额的完整激活加权 SVD，41/46 组 KL 更高。结论限于当前固定轨迹的单投影替换，不涵盖多轮独立训练或密码验证。

## P3.2.2 激活二阶矩的低秩近似

沿用 P3.2.1 的轨迹与误差上限。LoRA 因子秩始终为 4，变化的是激活二阶矩 C 的近似方式。比较对角矩阵、保留前 k 个特征方向（1、2、4、8、16）及完整矩阵。将剩余特征值替换为其均值以保持迹不变，因此 low1 指秩 1 修正加各向同性项，整体矩阵通常仍满秩。[energy.csv](../results/utility/energy.csv) 记录原始 C 前 k 个特征值之和占迹的比例，包含两组秩 4 不可行的输入。

每种模式只使用自己的代理矩阵拟合和选择。候选包括因子平均、普通 SVD、非正交对齐 SVD、本模式的加权 SVD 和沿用的 81 个正则化权重。完整 C 只用于生成各近似、事后评估与历史核对。完整组逐组复核 P3.2.1 的定点残差平方和、激活误差、KL 和 ΔNLL。对照采用 P3.1 限额内参数误差最小的候选，记为 B。

以测试 KL 的合计降幅定义保留率，即 Σ(KL_B − KL_k) / Σ(KL_B − KL_Full)。在查看结果前选定的目标是两个投影分别至少达到 90%。保留率可超过 100%，因为校准激活误差和测试 KL 的排序可能不同。按种子整体重采样 10000 次计算探索性区间。另检查逐组 KL 与 Full 比值的中位数、90 分位数和不超过 1.1 的组数，以避免少数高 KL 组主导解读。NLL 使用真实标签，单独报告。

重跑沿用本页 P3.1 环境。只复算统计可跳过第一条 Python 命令，改用仓库中的 [spectrum.csv](../results/utility/spectrum.csv) 作为输入。汇总见 [spectrum_summary.csv](../results/utility/spectrum_summary.csv)。

```bash
out=$(mktemp -d)/p322
python experiments/utility/spectrum.py "$ROOT" "$out"
python experiments/utility/spectrum_stats.py "$out"
```

这一步使用稠密矩阵做数值验证，未测量低秩实现的速度、内存或证明成本。固定文本已用于前两阶段，跨域泛化和长期训练效果有待独立验证。

### 结果

46 个可行组中，所有谱近似均逐组优于参数选择基线的 KL。按两投影各保留至少 90% 的标准，最低测试值为 k=1。前一特征方向的能量占比中位数为 out_proj 81.6%、v_proj 67.5%。固定校准文本下 v_proj 的输入相同，不能视作 24 次独立的谱采样。

| 近似 | out_proj 保留率 | v_proj 保留率 | KL ≤ 1.1 × Full 的组数 | KL / Full 的 90 分位数 |
|---|---:|---:|---:|---:|
| 对角 | 25.82% | 12.01% | 0/46 | 8.931 |
| k=1 | 99.23% | 101.72% | 35/46 | 1.212 |
| k=2 | 99.77% | 101.32% | 41/46 | 1.099 |
| k=4 | 100.17% | 102.08% | 44/46 | 1.034 |
| k=8 | 100.10% | 100.98% | 46/46 | 1.013 |
| k=16 | 100.13% | 99.85% | 46/46 | 1.005 |

若要求每组 KL 均不高于完整方案的 110%，最低测试值为 k=8。k=1 和 k=8 的真实标签 NLL 分别有 28 和 27 组低于参数选择基线。下一轮在新文本上分别检验 k=1 的总体收益与 k=8 的逐组稳定性。
