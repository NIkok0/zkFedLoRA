# zkFedLoRA 实验导航

从仓库根目录运行命令。历史表格和清单集中在 [results](results/)，目录名沿用原实验名。

## 先选验证范围

| 目标 | 命令 | 依赖与范围 |
|---|---|---|
| 轻量参考层 | `python -m zkfedlora` | Python 3.10+，合成数据 |
| P3.1 模型效用 | [实验配置与复验命令](utility/README.md) | 复算统计只需 NumPy，重跑需要 TinyStories-1M、PyTorch 和 Transformers |
| P3.3.2–4 双误差与证明 | [消融](utility/ablation/) · [闭环](utility/verified/) · [跨宽度](utility/transfer/) | 公开复验无需模型。核对训练因子需要本地重放 |
| P3.3.5 性能交叉点 | [同机串行复测](utility/boundary/) | Linux、Go 和 Python 标准库。查看[计时来源](results/utility/boundary/) |
| 单元测试与历史表格检查 | `bash experiments/check.sh tests` | Python、NumPy、Bash。按目录隔离同名模块，包含 utility 子目录的数值、路由与断点测试 |
| 复验仓库内的聚合证明 | `bash experiments/check.sh proofs` | Python 标准库、Bash、Go，首次构建需要下载模块。包括 P2.7.6 的单组与六组实验、P2.8.1 配对与同机对照、P2.8.2 并行结果及 P3.3.3–4 的公开证明 |
| 检查调度策略 | `python experiments/scheduler/schedule.py --memory-mib 4096 --rounds 8` | 输出可选方案与代价估计 |
| 复验递归证明 | [P2.9.1 独立验证说明](recursive_tree/README.md) | 另需外层证明、验证密钥和从可信渠道取得的密钥指纹 |

公开复验使用可信版本中的锚点和验证密钥摘要，不读取本地训练因子。配对实验重复检查同一批分层证明，不能把每次调用的证明数简单相加。历史计时、NLL 和内存统计不属于密码学证明的结论。

## 递归实验统一入口

[配置表](curve_chain/profiles.py) 按原 P2.10.5 至 P2.10.19 的顺序登记公开样例和电路开关。[各实验说明](curve_chain/README.md) 保留阶段编号。完整列表使用 `bash experiments/run.sh list`。

| 分组 | 实验 | 用途 |
|---|---|---|
| `core` | range、hybrid、interleave | 范围检查、混合布局与交错计时 |
| `core` | msm、route、generalize | 哈希与 MSM 消融、槽位布局、多种子验证 |
| `diagnostic` | recursion | 分解约束开销，仅运行求解器 |
| `history` | hetero 至 open | 异构 Rank、预算分配和开口策略的早期探索 |

```bash
bash experiments/run.sh list core
bash experiments/run.sh summary range "$ARCHIVE"
bash experiments/run.sh metrics msm "$MSM_DIR" route "$ROUTE_DIR" generalize "$SEED_DIR" > comparison.csv
bash experiments/run.sh verify range "$ARCHIVE/full/public" "$TRUSTED_PIN"
bash experiments/run.sh run msm "$ROOT" "$PRIVATE/msm"
```

- `summary` 从解压目录重新审计日志与工件，输出原始 JSON。`metrics` 接受一到多对配置名和目录，每种配置限一次。两者均不读取已生成的 summary.json。
- CSV 每行对应一组对照，列出外层约束数、FFT 域、外层 Setup 秒数、外层和串行证明耗时中位数（秒）、验证耗时中位数（毫秒）。原统计未提供的指标留空。MSM 仅计外层，recursion 仅报规模。不同配置的采样和分组方式见各自说明，跨配置比较前应核对口径。
- `verify` 独立复验证明。每组 SHA-256 指纹应来自独立可信渠道。包内 pins 只能用于一致性检查。
- `run` 需要下方的模型、语料和工具链。输出目录必须是新目录，包含私有输入和密钥。原分散的回放脚本已合并，复现请用统一入口。

## 研究主线

| 阶段 | 要回答的问题 | 复现入口 |
|---|---|---|
| 参考实现 | 如何核对 Q16 前向、梯度和更新？ | [VeriLoRA 基线](../baselines/verilora/README.md) · [Python 参考层](../zkfedlora/layer.py) · [Groth16](../proof/README.md) |
| Decoder 与 FL | 如何绑定训练、客户端准入和跨轮状态？ | [训练](../proof/DECODER_TRAINING.md) · [联邦轮次](../proof/DECODER_FL_ROUND.md) · [跨轮审计](../proof/DECODER_FL_CHAIN.md) |
| TinyStories-1M | 如何生成真实 LoRA 更新并检验聚合误差？ | [联邦实验代码](../zkfedlora/training/tinystories_federated_bench.py) · [聚合闭环](../zkfedlora/aggregation/tinystories_aggregation_loop.py) · [误差电路](../proof/aggregation_error.go) |
| P2.1–P2.3 | 如何降低矩阵开口和跨层连接成本？ | [折叠开口](tinystories_fold/) · [紧凑连接](tinystories_bridge/) · [常驻证明器](tinystories_resident_compact/) |
| P2.4–P2.6 | 动态 Rank 与证明规模如何影响成本？ | [动态证明链](tinystories_compact_chain/) · [配对消融](tinystories_ablation/) · [规模测试](proof_scaling/) |
| P2.7 | Dense 和 Gram 在哪些形状下各有优势？ | [宽度](aggregation_width_panel/) · [交叉点](adaptive_crossover/) · [选择器](backend_selector/) · [分块 Gram](block_gram/) |
| P2.7.5–6 | 分层误差预算能否连续通过八轮？ | [分层预算](hierarchical/) · [数值轨迹](hierarchical_loop/) · [单组证明](hierarchical_proofs/) · [双面板复验](hierarchical_proofs/panels/) |
| P2.8.1–2 | 相同更新和输出下，直接证明与分层证明的代价如何？ | [配对成本](flat_vs_tree/) · [固定 CPU 并行](parallel_tree/) |
| P2.8.3–4 | 资源约束和切换开销怎样影响选择？ | [静态调度](scheduler/USAGE.md) · [在线调度](scheduler/ONLINE.md) |
| P2.9.1 | 如何把同一把验证密钥下的五份证明压缩成一份？ | [递归复现](recursive_tree/) · [外层电路](../proof/recursive_tree_test.go) |
| P2.9.2 | 换用 BLS12-377 → BW6-761 后，五合一递归的生成和验证成本如何变化？ | [曲线链复现](curve_chain/) · [外层电路](../proof/curve_outer_test.go) |
| P2.9.3 | 批量多大时递归能节省通信或验证时间？ | [规模实验](curve_chain/README.md#p293) · [离线选择器](curve_chain/choose.py) |
| P2.9.4 | 如何压缩递归证明的公开输入，同时绑定有序节点？ | [摘要实验](curve_chain/README.md#p294) · [外层电路](../proof/curve_digest_test.go) |
| P2.9.5 | 如何拒绝单独有效但连接、权重或预算错误的聚合子证明？ | [完整树实验](curve_chain/README.md#p295) · [树约束](../proof/curve_tree_test.go) |
| P2.9.6 | 打包元数据和按节点角色选择承诺能减少多少递归约束？ | [三组对照](curve_chain/README.md#p296) · [压缩电路](../proof/curve_compact_test.go) |
| P2.9.7 | 对 48 位元数据使用定基乘法，跨过 FFT 边界能节省多少生成时间？ | [边界实验](curve_chain/README.md#p297) · [定基乘法](../proof/internal/recursion/metadata.go) |
| P2.9.8 | FFT 代价模型能否改进 Dense 与 Gram 的选择？ | [配对实验](fft_selector/) · [选择器](fft_selector/model.py) |
| P2.10 | 如何在电路中检查相邻轮次的状态交接与误差预算？ | [两轮实验](curve_chain/README.md#p210) · [跨轮电路](../proof/curve_transition_test.go) |
| P2.10.1 | 单体证明和逐轮证明在内存、验证时间和通信量上如何取舍？ | [同轨迹对照](curve_chain/README.md#p2101) · [窗口电路](../proof/curve_window_test.go) · [独立验证](../proof/curve_window_verify_test.go) |
| P2.10.2 | 七轮固定轨迹中，内存预算和密钥复用如何改变窗口选择？ | [五种划分](curve_chain/README.md#p2102) · [调度评估](curve_chain/mixed_summary.py) · [混合验证](../proof/curve_mixed_test.go) |
| P2.10.3 | 换训练种子后，如何根据 FFT 域和内存预算选择连续窗口？ | [全划分实验](curve_chain/README.md#p2103) · [动态规划](curve_chain/schedule.py) · [分区验证](../proof/curve_sweep_test.go) |
| P2.10.4 | 真实训练中的 Rank 变化如何影响三轮内层与递归外层证明？ | [跨 Rank 对照](curve_chain/README.md#p2104) · [训练](curve_chain/rank_replay.py) · [独立验证](../proof/curve_rank_run_test.go) |
| P2.10.5 | 不同客户端 Rank 能否共用聚合证明密钥并约束补零？ | [异构实验](curve_chain/README.md#p2105) · [原生训练](curve_chain/hetero_replay.py) · [补零电路](../proof/curve_hetero_test.go) |
| P2.10.6 | 原生异构 Gram 能减少多少约束，密钥选择需要多少开销？ | [配对实验](curve_chain/README.md#p2106) · [紧凑因子电路](../proof/curve_native_test.go) · [汇总](curve_chain/native_summary.py) |
| P2.10.7 | 固定总 Rank 后，能否跨客户端排列与不同 Rank 组合复用同一把组密钥？ | [实验](curve_chain/README.md#p2107) · [路由](../proof/aggregation_budget.go) · [核对](curve_chain/budget_summary.py) |
| P2.10.8 | 多轮调整客户端 Rank 后能否继续复用同一套证明密钥？ | [实验](curve_chain/README.md#p2108) · [运行](run.sh) · [核对](curve_chain/dynamic_summary.py) |
| P2.10.9 | 相同 Rank 预算下，训练信号能否改善分配效果并复用证明密钥？ | [实验](curve_chain/README.md#p2109) · [分配策略](curve_chain/adaptive_replay.py) · [核对](curve_chain/adaptive_summary.py) |
| P2.10.10 | 固定每组 Rank 组合后，客户端分配顺序能否稳定改善 NLL？ | [实验](curve_chain/README.md#p21010) · [调度](curve_chain/ablation_replay.py) · [汇总](curve_chain/ablation_summary.py) |
| P2.10.11 | 总 Rank 跨轮变化时，分档能否减少证明成本并保持外层验证密钥不变？ | [实验](curve_chain/README.md#p21011) · [电路](../proof/aggregation_budget.go) · [汇总](curve_chain/bucket_summary.py) |
| P2.10.12 | 每轮由根节点统一打开起始承诺，低 Rank 组证明能否跨越 FFT 域门槛？ | [实验](curve_chain/README.md#p21012) · [配对证明](../proof/curve_pair_test.go) · [约束统计](curve_chain/optimization/open_profile.py) |
| P2.10.13 | 批量范围检查能否同时降低组证明和三轮递归证明的成本？ | [实验](curve_chain/README.md#p21013) · [边界测试](../proof/curve_range_test.go) · [汇总](curve_chain/range_summary.py) |
| P2.10.14 | 在三轮窗口中，限制批量检查的组数能否避免外层 FFT 域翻倍并节省总时间？ | [实验](curve_chain/README.md#p21014) · [选择与汇总](curve_chain/hybrid_summary.py) |
| P2.10.15 | 交错计时后混合方案还能节省多少时间，何时能摊平 Setup？ | [实验](curve_chain/README.md#p21015) · [配对统计](curve_chain/interleave_summary.py) |
| P2.10.16 | 每个批量槽位新增的约束来自哪里，复用哈希比特能否跨过 FFT 边界？ | [实验](curve_chain/README.md#p21016) · [计数器](curve_chain/optimization/recursion_profile.py) · [审计](curve_chain/recursion_summary.py) |
| P2.10.17 | 复用哈希比特和同轮 MSM 能否让更多批量槽位留在小 FFT 域？ | [实验](curve_chain/README.md#p21017) · [汇总](curve_chain/msm_summary.py) |
| P2.10.18 | 固定 8 个批量槽位时，集中与分散分配如何影响约束及三轮证明时间？ | [实验](curve_chain/README.md#p21018) · [审计](curve_chain/route_summary.py) |
| P2.10.19 | 共享 MSM 如何影响递归验证的边际成本，8/9 槽位临界点能否跨种子复现？ | [实验](curve_chain/README.md#p21019) · [审计](curve_chain/generalize_summary.py) |

## 从零重跑

- Go 工具链版本和 gnark 依赖以 [go.mod](../proof/go.mod) 为准。CPU 训练可参考本次环境的 Python 3.12、NumPy 2.3.5、PyTorch 2.10.0+cpu、Transformers 4.57.6。并行实验使用 Linux、taskset、procfs 和至少 8 个可用逻辑 CPU。
- 用[模型与语料清单](results/tinystories_alignment_long_horizon/environment.json)核对版本和哈希。训练脚本中的 ROOT 指向包含 tiny-stories-1m 的父目录。每次运行使用仓库外全新工作目录，保留生成的私有输入与密钥在本地。
- 先读阶段说明。部分训练与统计脚本会覆盖目录中的结果表。只想验证现有数据时使用上面的 check.sh。调度实跑和递归证明包按各阶段说明单独生成。
- P2.7.6 以后的聚合实验验证给定客户端承诺和候选输出间的误差界。该结论依赖可信锚点，不能单独证明本地 SGD、数据来源或 SVD 最优性。

## 全部实验目录

早期目录有些只保存结果，生成器集中在 [zkfedlora](../zkfedlora/) 和 [proof](../proof/) 下。下表按用途收录当前实验目录，点击目录名查看原始文件。

- **CPU 与常驻证明器** [phase5_cpu](results/phase5_cpu/) · [phase5_profile](results/phase5_profile/) · [resident_prover](results/resident_prover/) · [resident_longrun](results/resident_longrun/)
- **Decoder 结构** [baselines](results/decoder_baselines/) · [constraints](results/decoder_constraints/) · [scaling](results/decoder_scaling/) · [rank](results/decoder_rank/) · [width](results/decoder_width/) · [sequence](results/decoder_sequence/) · [extended_sequence](results/decoder_extended_sequence/) · [local_steps](results/decoder_local_steps/)
- **Decoder 语句与连接** [statement](results/decoder_statement/) · [bridge](results/decoder_bridge/) · [bridge_sponge](results/decoder_bridge_sponge/) · [fixed_base](results/decoder_fixed_base/) · [fixed_rank](results/decoder_fixed_rank/) · [fixed_width](results/decoder_fixed_width/) · [packing](results/decoder_packing/) · [packed_trace](results/decoder_packed_trace/) · [round_parallel](results/decoder_round_parallel/) · [round_parameter_reuse](results/decoder_round_parameter_reuse/)
- **TinyStories 训练和聚合** [federated](results/tinystories_federated/) · [projection](results/tinystories_projection/) · [joint_projection](results/tinystories_joint_projection/) · [sequence](tinystories_sequence/) · [layout](tinystories_layout/) · [aggregation_loop](results/tinystories_aggregation_loop/) · [aggregation_error](results/tinystories_aggregation_error/) · [aggregation_scaling](results/tinystories_aggregation_scaling/)
- **因子对齐与 SVD** [factor_alignment](results/tinystories_factor_alignment/) · [alignment_long_horizon](results/tinystories_alignment_long_horizon/) · [alignment_replication](results/tinystories_alignment_replication/) · [svd_chain](results/tinystories_svd_chain/)
- **Rank 选择与转换** [value_rank](results/tinystories_value_rank/) · [minimum_rank](results/tinystories_minimum_rank/) · [minimum_policy](tinystories_minimum_policy/) · [rank_adaptive](tinystories_rank_adaptive/) · [rank_frontier](tinystories_rank_frontier/) · [rank_lift](results/tinystories_rank_lift/) · [rank_transition](results/tinystories_rank_transition/) · [rank9_chain](results/tinystories_rank9_chain/) · [joint9](tinystories_joint9/) · [split9](tinystories_split9/)
- **动态策略与协议成本** [adaptive](results/tinystories_adaptive/) · [mandatory](results/tinystories_mandatory/) · [dynamic_loop](tinystories_dynamic_loop/) · [dynamic_panel](tinystories_dynamic_panel/) · [protocol_cost](tinystories_protocol_cost/) · [bundle](tinystories_bundle/)
- **紧凑证明与消融** [fold](tinystories_fold/) · [bridge](tinystories_bridge/) · [resident_compact](tinystories_resident_compact/) · [compact_chain](tinystories_compact_chain/) · [ablation](tinystories_ablation/) · [proof_scaling](proof_scaling/)
- **聚合电路** [aggregation_scale](results/aggregation_scale/) · [aggregation_width_panel](aggregation_width_panel/) · [adaptive_crossover](adaptive_crossover/) · [backend_selector](backend_selector/) · [block_gram](block_gram/) · [fft_selector](fft_selector/)
- **分层、调度与递归** [hierarchical](hierarchical/) · [hierarchical_loop](hierarchical_loop/) · [hierarchical_proofs](hierarchical_proofs/) · [flat_vs_tree](flat_vs_tree/) · [parallel_tree](parallel_tree/) · [scheduler](scheduler/) · [recursive_tree](recursive_tree/) · [curve_chain](curve_chain/)
