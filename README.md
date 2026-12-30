# zkFedLoRA

zkFedLoRA 研究联邦 LoRA 微调的零知识验证，涵盖 Q16 训练、Dense 与 Gram 聚合误差证明、分层预算、资源调度，以及五合一 Groth16 递归验证。

**[后续工作与换机续跑](TODO.md)** · [实验导航与复现指南](experiments/README.md) · [分层联邦证明](experiments/hierarchical_proofs/panels/) · [在线调度](experiments/scheduler/ONLINE.md) · [递归验证](experiments/recursive_tree/)

[论文 PDF](paper/zkFedLoRA.pdf) · [LaTeX 主稿](paper/main.tex) · [编译与图表更新](paper/README.md)

## 联邦 LoRA 聚合验证

| 研究问题 | 实验与复现 | 结果 |
|---|---|---|
| 候选升秩能否满足双误差约束 | [变秩证明](experiments/utility/variable/) · [效用消融](experiments/utility/ablation/) | [未筛选种子](experiments/results/utility/ablation/) |
| 怎样摊销电路初始化开销 | [多秩复用](experiments/utility/reuse/) · [混合容量](experiments/utility/hybrid/) · [稳健泛化](experiments/utility/robust/) | [尾部风险](experiments/results/utility/tail/) |
| 真实训练结果能否进入证明闭环 | [多种子闭环](experiments/utility/verified/) · [跨模型与宽度](experiments/utility/transfer/) | [闭环](experiments/results/utility/verified/) · [跨模型](experiments/results/utility/transfer/) |
| Dense 和共享 Gram 在何处交叉 | [P3.3.5 串行复测与断点续跑](experiments/utility/boundary/) | [主网格](experiments/results/utility/boundary/grid.csv) · [分批计时](experiments/results/utility/boundary/measured.csv) |

## 复现递归实验

从仓库根目录运行以下命令。默认使用仓库内 7 份公开归档，需要 Linux、Bash、Python 3.12 和 [Go](proof/go.mod)。首次编译需要下载模块。输出目录须在仓库外且尚不存在。

~~~bash
bash experiments/run.sh paper ../paper-results
~~~

程序校验归档摘要，重算历史 JSON，复验 17 组共 210 份外层证明。完成标志是输出目录中的 `audit.json`。仓库内的 SHA-256 清单以所检出的提交为信任起点，不能独立证明原始数据来源。默认模式报告历史耗时。

| 结果 | 统计范围 |
|---|---|
| [main.csv](experiments/results/recursive/main.csv) | 17 组对照的约束、FFT 域、Setup、证明和验证耗时。未测项留空 |
| [ablation.csv](experiments/results/recursive/ablation.csv) | 固定五个槽位，比较基线、哈希复用、MSM 复用与联合优化 |
| [scaling.csv](experiments/results/recursive/scaling.csv) | 16 组客户端数、宽度和 Rank 组合的编译规模 |
| [windows.csv](experiments/results/recursive/windows.csv) | 24 种窗口配置的编译规模及预测残差。layout 列按文本读取以保留前导零 |

需要重新训练时，将 `ROOT` 指向包含 `tiny-stories-1m/` 的目录。模型和语料版本见[清单](experiments/results/tinystories_alignment_long_horizon/environment.json)。目录应包含模型配置、pytorch_model.bin、tokenizer.json、分词器配置和 TinyStoriesV2-GPT4-valid.txt。回放环境使用 Python 3.12、NumPy 2.3.5、PyTorch 2.10.0 CPU 和 Transformers 4.57.6。

~~~bash
# 重跑四条路径，并逐字节核对训练日志。证明仍来自归档。
bash experiments/run.sh paper ../paper-replay --model-root "$ROOT"

# 高开销模式。逐项重训并重新生成密钥和证明。
bash experiments/run.sh paper ../paper-fresh --model-root "$ROOT" --fresh
~~~

`--fresh` 的输出含私有见证和密钥，请勿发布整个目录。训练复现要求浮点日志完全一致，平台或依赖不同可能导致失败。单项重跑与独立指纹复验见[实验指南](experiments/README.md)。

## 运行

Python 3.10+ 可运行参考演示。完整 Python 测试另需 NumPy。公开证明复验需要 Bash 和 [Go 工具链](proof/go.mod)，无需下载训练模型。

~~~sh
python -m zkfedlora
bash experiments/check.sh tests
bash experiments/check.sh proofs
~~~

演示使用固定合成样例。测试覆盖 48 组随机矩形尺寸、负数舍入、形状和范围错误、旧轮次及工件替换。明文 replay 需要完整输入与承诺开口，作为证明电路的调试参考。

从预登记 token 窗口到因果 decoder 的 LoRA 更新见 [decoder 端到端证明](proof/DECODER_TRAINING.md)。客户端准入、FedAvg 和独立审计见 [可验证联邦轮次](proof/DECODER_FL_ROUND.md)、[跨轮状态衔接](proof/DECODER_FL_CHAIN.md) 与 [持久化轮次存储](proof/DECODER_STORE.md)。另有 [联合验证](proof/LINKED_TRAINING.md) 和 [独立 Groth16 对照](proof/README.md)。

矩阵关系实验比较 dense 与低秩图，并分别运行逐点和同张量多点批量开口。见 [承诺式矩阵图实验](proof/opening/PRIVATE_GRAPH.md) 和 [透明矩阵图基线](proof/opening/README.md)。VeriLoRA 对照的 CPU 脚本和 CUDA 微基准见 [baselines/verilora](baselines/verilora/)。

## 源码导航

| 功能 | 实现 |
|---|---|
| TinyStories 训练与联合投影 | [training](zkfedlora/training/) |
| 聚合、Rank 策略与误差证明 | [Python 实验](zkfedlora/aggregation/) · [Go 选择器与 Gram 内核](proof/internal/aggregation/) |
| 递归验证 | [元数据折叠与槽位布局](proof/internal/recursion/) · [多轮电路](proof/curve_window_test.go) |
| 哈希与 MSM | [优化构建和性能分析](experiments/curve_chain/optimization/) |
| 基准与历史探索 | [benchmarks](zkfedlora/benchmarks/) · [archive](zkfedlora/archive/) · [已存结果](experiments/results/) |

Python 源文件按功能存放，共用 `zkfedlora` 命名空间。导入和命令沿用原模块名，例如 `python -m zkfedlora.aggregation_scale --help`。新增模块的文件名须在各目录中唯一。Go 编译标签仍由 [layout](proof/internal/layout/) 选择宽度、Rank 和序列长度。证明 CLI 和依赖主包私有类型的电路保留在 [proof](proof/)。

## 实验主线

| 研究问题 | 入口 |
|---|---|
| Dense 与 Gram 在何种形状下更省约束 | [交叉点](experiments/adaptive_crossover/) · [分块](experiments/block_gram/) |
| 如何核对 TinyStories 多轮聚合误差 | [分层训练](experiments/hierarchical_loop/) · [公开证明](experiments/hierarchical_proofs/) |
| 如何降低递归证明的哈希与 MSM 成本 | [统一入口](experiments/README.md#递归实验统一入口) · [实验细节](experiments/curve_chain/) |

运行 `bash experiments/run.sh list` 查看递归配置。[历史数据](experiments/results/) 与运行脚本分开存放。聚合证明验证承诺与输出之间的误差界，本地 SGD 正确性和数据来源需要额外证明。

## 本版算术约定

- 行向量布局，冻结基座为 W₀，LoRA 为 B·A，缩放 α/r 固定为 1。独立投影基线接收外部梯度，decoder 模式在电路内推导上游梯度 G。
- 输入和参数按 S=2^f 编码，默认 f=16。低秩中间量 U=XB 和 V=GAᵀ 以 S² 保存，常规和低秩路径都将前向与三组梯度累加至 S³ 再按 S² 舍入回 S。冻结基座项以 S 对齐。SGD 在学习率乘梯度后按 S 舍入。
- 除数 D 的商余数满足 z=Dq+r，且 -⌊D/2⌋ ≤ r < D-⌊D/2⌋。一半时向正方向舍入。固定边界用于保留乘法重排的语义；原公开实现的其他算子边界需要单独复核。
- 参考层以相同的保守上界限制 dense 与低秩临时量，拒绝越界。在密码学后端需用公开上界或约束证明这些范围，保证嵌入目标域时整数语义成立。
- 摘要使用带域和长度的 SHA-256 编码，张量按形状和小端有符号 64 位条目编码。样例中的固定盐只用于公开合成数据。私有输入承诺需要随机盐和恰当的证明内开口约束。公开语句中的输入承诺当前只绑定 X/G。

## 旧仓库借鉴

参考 [zk_audit_fl 固定版本](https://github.com/NIkok0/zk_audit_fl/tree/2a65b7e178737a7d0b99fe3d82d26e31107e21b3) 的以下实现。

- [src/fl/proven_round.py](https://github.com/NIkok0/zk_audit_fl/blob/2a65b7e178737a7d0b99fe3d82d26e31107e21b3/src/fl/proven_round.py) 将服务器计划、独立 verifier 与实际用于聚合的模型快照绑定。新项目后续沿用这一验收顺序。
- [fp32-training/src/membership.rs](https://github.com/NIkok0/zk_audit_fl/blob/2a65b7e178737a7d0b99fe3d82d26e31107e21b3/fp32-training/src/membership.rs) 和 [fedavg.rs](https://github.com/NIkok0/zk_audit_fl/blob/2a65b7e178737a7d0b99fe3d82d26e31107e21b3/fp32-training/src/fedavg.rs) 分别提供登记/批次及接受集合的设计参考。新项目的数据是 token 序列，聚合规则采用有符号定点的等权因子平均。
- [spartan-cnn](https://github.com/NIkok0/zk_audit_fl/tree/2a65b7e178737a7d0b99fe3d82d26e31107e21b3/spartan-cnn) 的 signed range、quotient/remainder 约束和 prepare/prove/verify 分离可以借鉴到本项目的单层证明。

