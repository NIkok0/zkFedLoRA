# LoRA 矩阵证明与 Q16 更新联合验证

联合验证沿用 projection-sgd/v1 的公开训练语句，包含轮次、数据承诺、冻结基座、初始 adapter 和最终 adapter 摘要。验证者读取该语句、可信的 linked Groth16 验证密钥和一个 ZTL1 bundle。

- 矩阵证明覆盖六条有限域 LoRA 矩阵关系，复用承诺式 Sumcheck 和隐藏批量开口。
- Groth16 验证冻结基座贡献、带符号定点范围、舍入、一次 SGD 与原语句编码。LoRA 矩阵分支的原始累加量从共享张量导入。
- 群等式和电路等式共用一份掩码响应，认证两端使用同一份输入和梯度。桥接的群运算在电路外完成。

## 绑定过程

固定桥接顺序为 X、G、A、B、DeltaY、GradA、GradB、DeltaX。原始单层为 \(2\times3\) 输入、输出宽度 4、rank 1。矩阵图宽度为 4，X 每行补一个零，B 补一个零行。Groth16 约束导入的 GradB 最后一行和 DeltaX 最后一列为零。八组张量在聚合时补齐到同一长度，Groth16 和群验证使用相同的生成元前缀。

设矩阵证明中的第 \(i\) 个相应隐蔽承诺为 \(C_i=\langle T_i,G\rangle+r_iH\)，Groth16 中的对应向量为 \(T_i'\)。两个阶段都重算同一个公开语句的摘要。

1. Groth16 的候选张量用带随机盐的 Poseidon2 摘要 \(D_T\) 固定。将训练语句摘要、全部图张量承诺和 \(D_T\) 带入 transcript 派生 \(\rho\)。生成 \(C_*=\sum_i\rho^i C_i\)。
2. 为当前 bundle 随机采样掩码向量 \(m\)、盲因子 \(t\) 及掩码盐。把 Pedersen 掩码承诺 \(M=\langle m,G\rangle+tH\)、带盐掩码摘要 \(D_m\) 和上一阶段摘要纳入 transcript，派生 \(e\)。
3. 公开 \(z=m+e\sum_i\rho^i T_i\) 及 \(z_r=t+e\sum_i\rho^i r_i\)。群验证检查 \(\langle z,G\rangle+z_rH=M+eC_*\)。Groth16 检查 \(D_T,D_m\) 对应私有轨迹和掩码，且 \(z=m+e\sum_i\rho^i T'_i\)。
4. 验证矩阵 proof 的应用上下文等于当前训练语句的派生摘要，再用同一语句验证 Groth16。两侧验证和群等式均通过才接受 bundle。

\(D_T\) 把电路轨迹固定在批量挑战之前，\(D_m\) 把电路掩码固定在响应挑战之前。否则证明器可能在挑战后选择可抵销的张量或掩码。公开响应由新鲜掩码覆盖，矩阵值、掩码、承诺盲因子和盐不写入 bundle。完整组合的形式化健全性与零知识分析仍待完成。

## 复现

从项目根目录运行，linked 模式需要自己的 Groth16 参数。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-linked "$demo/keys"
python3 -m zkfedlora.proof_fixture "$demo/fixture"
"$demo/zkfed-proof" prove-linked "$demo/keys" "$demo/fixture/statement.bin" \
  "$demo/fixture/witness.json" "$demo/linked.bin"
"$demo/zkfed-proof" verify-linked "$demo/keys/vk.bin" "$demo/fixture/statement.bin" "$demo/linked.bin"
python3 -m zkfedlora.linked_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

固定样例实测 Groth16 有 **797,608 条约束**。矩阵 proof **7,404 B**，Groth16 proof **196 B**，含承诺、摘要、响应和帧头的完整 bundle **8,316 B**。公开训练语句和验证密钥单列。

端到端验收覆盖轮次、最终 adapter 摘要、轨迹与掩码摘要、掩码响应、两个子证明的替换，以及使用新语句摘要提交错误 SGD 输出。Go 电路测试还构造了一个具有有效矩阵证明和有效群响应的对抗性用例，其 Groth16 轨迹使用不同的梯度，电路拒绝了该组合。

此处的投影基线从外部取得 X、G。[decoder 端到端证明](DECODER_TRAINING.md) 从已登记的 token 窗口及因果 decoder 的前后向推导并约束 X、G。

