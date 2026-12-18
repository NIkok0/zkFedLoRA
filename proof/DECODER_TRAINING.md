# 从已登记 token 到 LoRA SGD 更新

该原型从一个预登记的 3-token 窗口出发，证明两位置因果 decoder 的前向、loss 梯度和一次 LoRA 更新。验证端读取授权计划、公开语句、可信 decoder 验证密钥和联合证明。token、盐、Merkle 路径、激活与梯度属于私有见证。

## 固定模型与整数语义

- 词表大小 4，模型宽度 3，V 投影宽度 4，LoRA rank 1。单个因果注意力头后接输出投影、残差、宽度 2 的 ReLU FFN、残差和词表头。
- 位置和 token embedding 都是常量。Q、K 由 embedding 的前两个坐标确定，V 是现有 LoRA 更新的目标。首行注意力只能访问自身。次行从 16 个有序 token 对的 Q16 scaled-dot-product softmax 表选择权重。表值由测试从冻结模型规格重算，两个权重在 Q16 中相加等于 1。
- 窗口 $[t_0,t_1,t_2]$ 的输入是 $[t_0,t_1]$，监督标签是 $[t_1,t_2]$。使用 Q16 半平方和 loss，反向以 $\mathrm{logits}-\mathrm{onehot}$ 开始。矩阵算子在整点积之后重缩放，反向采用约定的直通舍入规则。ReLU 在零点的梯度为零。
- 这个固定原型采用有符号 32 位缩放值、静态 Q/K 查表和平方损失。通用序列、浮点自动微分、可变长 softmax、交叉熵和多层模型属于后续扩展。

## 数据与语句绑定

[可验证联邦轮次](DECODER_FL_ROUND.md) 将本页的客户端证明接入服务端准入和聚合。

登记端为 4 个窗口分别采样随机盐。叶节点用 Poseidon2 绑定位置、盐和三个 token。公开训练语句附带登记根和 slot。授权计划固定根、slot、run、轮次、客户端、步骤、父状态、训练配置、冻结基座和起始 adapter 摘要。验证者需通过可信渠道取得计划和固定模型的验证密钥。

Groth16 在电路内验证 token 范围与 Merkle 路径，重建 $X$，从被证明的 V 投影结果重建 decoder loss 和 $G$，最后核对共享 LoRA 张量和更新结果。授权计划在验证前匹配，公开语句整体进入矩阵与 Q16 绑定 transcript。证明仍由同一份矩阵证明与 Groth16 证明组成，附有掩码响应与公开承诺。

## 运行

从项目根目录运行，需要 Go 1.26.8+ 和 Python 3.10+。单独生成 decoder 的 Groth16 参数。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" decoder-fixture "$demo/fixture"
"$demo/zkfed-proof" setup-decoder "$demo/keys"
"$demo/zkfed-proof" prove-decoder "$demo/keys" "$demo/fixture/statement.bin" \
  "$demo/fixture/witness.json" "$demo/fixture/membership.json" "$demo/decoder.bin"
"$demo/zkfed-proof" verify-decoder "$demo/keys/vk.bin" "$demo/fixture/plan.bin" \
  "$demo/fixture/statement.bin" "$demo/decoder.bin"
python3 -m zkfedlora.decoder_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

验收脚本使用与证明端分开的目录。除合法 proof 外，测试还替换公开根、slot、轮次和私有 Merkle 路径，并用另一个 $G$ 重新生成合法与旧单层投影相符的梯度、adapter 与摘要，检查 decoder 仍然拒绝该训练轨迹。

同一客户端连续生成多步或多轮证明时，可以运行 `serve-decoder-prover KEYS`。进程在启动时加载约束系统和 proving key，并通过本地管道接收请求。生成的联合证明可直接交给上面的验证命令。 [请求格式和运行示例](../experiments/results/resident_prover/README.md)

使用 `go build -tags zkfed_rank2` 构建 rank 2 decoder。为这个构建单独运行 `setup-decoder`，并用对应构建和参数执行证明、验证与审计。公开语句和授权计划会绑定 rank 2 配置。受控实验可在 prover 和 verifier 上将 `ZKFED_DECODER_MATRIX` 设为 `dense-per-point`、`low-rank-per-point` 或 `low-rank-batched`，默认采用低秩批量开口。 [实验与复现命令](../experiments/results/decoder_rank/README.md)

用 `go build -tags zkfed_rank2,zkfed_width8` 构建宽度 8 的 rank 2 decoder。V 投影宽度也为 8，注意力仍使用前两个坐标，FFN 隐层宽度仍为 2。这个构建需自己的 decoder 参数，语句和授权计划同时绑定模型维度与 rank。 [宽度消融与运行方式](../experiments/results/decoder_width/README.md)

固定样例的 decoder 电路有 **802,774 条约束**。矩阵 proof 为 **7,404 B**，Groth16 proof 为 **196 B**，联合 bundle 为 **8,316 B**。公开语句、授权计划与验证密钥另计。

模型参考 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 的因果注意力与位置前馈层。这里的离散算术、冻结矩阵和固定数据计划定义了本原型的公开语句。

