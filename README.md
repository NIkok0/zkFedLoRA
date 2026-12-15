# zkFedLoRA

zkFedLoRA 研究联邦 LoRA 微调的零知识验证，涵盖 Q16 训练、Dense 与 Gram 聚合误差证明、分层预算、资源调度，以及五合一 Groth16 递归验证。

**[实验导航与复现指南](experiments/README.md)** · [分层联邦证明](experiments/hierarchical_proofs/panels/) · [在线调度](experiments/scheduler/ONLINE.md) · [递归验证](experiments/recursive_tree/)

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

[Phase 5 单机 CPU 消融](experiments/phase5_cpu/README.md) 提供矩阵维度扫描、分阶段数据及独立的 decoder 联合证明测量。
[Phase 5 证明器剖析](experiments/phase5_profile/README.md) 拆解隐藏开口和完整 decoder 的耗时，提供 IPA 生成元折叠优化的同机前后对照。
[常驻 decoder prover](experiments/resident_prover/README.md) 提供客户端跨轮复用 proving key 的运行方式、对照跑分和联邦回归。
[常驻 prover 长跑](experiments/resident_longrun/README.md) 记录连续请求的尾延迟、RSS 和 Groth16 阶段开销。
[Decoder 的 LoRA rank 消融](experiments/decoder_rank/README.md) 比较 rank 1 和 rank 2 的完整证明，以及更宽矩阵上的三条证明路径。
[Decoder 宽度消融](experiments/decoder_width/README.md) 固定 rank 2，比较模型宽度 3 和 8 的矩阵与完整证明，三条矩阵路径在同一 worker 中交替测量。

## 模块和缺口

| 模块 | 当前状态 | 后续交付 |
|---|---|---|
| baselines/verilora/ | 固定上游提交、CPU 对照与 CUDA 微基准 | CUDA 适配与同机 GPU 基线 |
| zkfedlora/arithmetic.py | 精确整数、带符号范围、商余数规则，固定电路已引入对应约束 | 扩展模型配置和整数上界 |
| zkfedlora/layer.py | Dense 和低秩实算，暴露共享的 U、V 与舍入前输出 | 与训练框架对齐张量和定点边界 |
| zkfedlora/statement.py | 版本化语句编码；Groth16 电路验证完全相同的摘要 | 绑定真实数据登记与 batch 路径 |
| proof/ | 固定形状的 Groth16 对照、矩阵与 Q16 联合证明、带数据路径的 decoder 训练证明 | 扩展模型和数据登记容量 |
| proof/opening/ | 透明和隐藏矩阵图；联合模式复用隐藏批量开口绑定定点训练语句 | 增加形状和联合证明的正式安全分析 |
| Transformer | 单层双位置因果 decoder、登记窗口、平方 loss 和反传绑定 X、G | 扩展序列、批次、层数和 loss 算子 |
| FL | 轮次授权与准入、Q16 FedAvg、全链审计、单机持久化和并发提交 | 网络服务、跨机器一致性与规模扩展 |
| 扩展和实验 | CPU 正确性、矩阵证明大小与分项计时 | 独立 ZK prover 对照、CUDA 性能、通信量和训练质量 |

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

