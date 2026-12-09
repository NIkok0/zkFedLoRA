# 单层 Groth16 验证

本页描述独立 Groth16 对照。使用承诺式 Sumcheck 和 Q16 电路的联合模式见 [联合训练验证](LINKED_TRAINING.md)。

首个密码学基线沿用 Python 参考层的公开语句编码，使用 gnark Groth16 和 BN254。固定电路支持两行输入、输入宽度 3、输出宽度 4、rank 1、Q16、学习率 1/64、LoRA 缩放 1，以及普通 SGD。本阶段的激活 X 和上游损失梯度 G 由外部提供。

电路约束低秩前向、三个梯度、公共舍入边界、SGD 更新与 SHA-256 语句绑定。带符号输入与输出有 32 位范围约束。固定维度给中间整数绝对值提供小于 2^98 的静态上界，远小于 BN254 标量域的一半。电路内部计算语句摘要，包括轮次和训练配置。验证端收到完整公开语句后复算同一摘要，将 256 位哈希分成两个 128 位域元素，避免压成单个域元素。验证端无需 X、G、私有盐或参与者参数开口。

## 运行

在项目根目录启动。需要 Python 3.10+ 和 Go 1.26.8+，Go 依赖通过 go.mod 和 go.sum 固定。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
python3 -m zkfedlora.proof_fixture "$demo/fixture"
"$demo/zkfed-proof" setup "$demo/keys"
"$demo/zkfed-proof" prove "$demo/keys" "$demo/fixture/statement.bin" \
  "$demo/fixture/witness.json" "$demo/proof.bin"
"$demo/zkfed-proof" verify "$demo/keys/vk.bin" "$demo/fixture/statement.bin" "$demo/proof.bin"
~~~

使用同一份公开语句和同一份见证生成 dense 路径的证明：

~~~sh
"$demo/zkfed-proof" setup "$demo/dense-keys" dense
"$demo/zkfed-proof" prove "$demo/dense-keys" "$demo/fixture/statement.bin" \
  "$demo/fixture/witness.json" "$demo/dense.bin"
"$demo/zkfed-proof" verify "$demo/dense-keys/vk.bin" "$demo/fixture/statement.bin" "$demo/dense.bin"
~~~

~~~sh
python3 -m zkfedlora.proof_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

正常输出 ACCEPT 加公开语句摘要。验收脚本会在独立目录放入原始证明与公开语句并调用 verifier，覆盖公开字段篡改、非法编码以及证明生成端的错误梯度和重绑定的错误 SGD 结果。

固定样例的 dense 电路有 **784,953 条约束**，低秩电路有 **784,935 条约束**。两者重用原始 SHA-256 语句，各自生成验证密钥。模型扩展需重新建电路并测量成本。

## 接口边界

- Setup 为固定电路生成开发用参数。验证者需要通过可信渠道获得对应的 VK，并使用由应用授权的公开语句。客户端可为其他轮次或其他输入生成有效证明，因此 FL 服务需单独校验 active round、登记承诺和上传 adapter。
- X 和 G 当前由一份带盐承诺绑定到语句。完整 Transformer 需要把它们约束到承诺数据、前向和 loss 的计算。
- 电路约束内部前向与输入梯度，公开结果绑定最终 adapter。后续多层组合需要继续约束这些中间量的消费方。
- [矩阵实验](opening/README.md) 在原始有限域的 LoRA 分支实现 Sumcheck 与逐点或批量 IPA 开口。完整单层仍由 Groth16 覆盖。

