# LoRA 矩阵关系证明基准

对同一组确定性合成输入，在 BN254 标量域逐元素对照两条路径的四组输出：adapter 前向、A 和 B 的梯度、adapter 对输入梯度的贡献。两条路径各包含六条矩阵关系。

| 路径 | 共享中间量 | 消费关系 |
| --- | --- | --- |
| Dense | ΔW = BA，GradW = XᵀG | ΔY = XΔW，GradA = BᵀGradW，GradB = GradW Aᵀ，ΔX = GΔWᵀ |
| 低秩 | U = XB，V = GAᵀ | ΔY = UA，GradA = UᵀG，GradB = XᵀV，ΔX = VBᵀ |

验证函数接受图、承诺和证明，使用公开确定的生成元。每个张量承诺一次，生产端、消费端及转置视图都使用同一承诺。证明过程对每条矩阵乘法随机选择输出行列的 MLE 坐标，只沿乘法内维做 Sumcheck，最终生成三个需要认证的 MLE 声明。跨图及多点挑战使用带域分离的 Fiat–Shamir transcript。

逐点配置对每个声明分别运行 IPA。批量配置先绑定同一张量的每个点和求值，再用挑战的幂线性合并各 MLE 权重向量及求值，生成一次 IPA。生成元用 bn254.HashToG1 确定性派生。公开向量 IPA 的折叠关系参考 [Bulletproofs §3](https://doi.org/10.1109/SP.2018.00020)。

## 运行

从项目的 proof/ 目录运行：

~~~sh
go test -buildvcs=false -mod=readonly ./...
go run -buildvcs=false -mod=readonly ./cmd/matrixbench -n 8 -d 16 -r 2 -repeats 3
go run -buildvcs=false -mod=readonly ./cmd/matrixbench -n 8 -d 32 -r 2 -repeats 3
~~~

n、d、r 允许 1 到 64 内的 2 的幂，且 r ≤ d。每组先预热一次，再取样本耗时的中位数。见证生成、承诺、证明生成和验证分别计时。证明负例覆盖错误矩阵关系、共享中间量、求值顺序、承诺与开口消息。

## 一次 CPU 运行

n=8、d=32、r=2，Intel Xeon Platinum 8573C，Go 1.26.8，预热后每组 3 次，承诺的 MSM 使用一个任务。时间单位为毫秒。

| 路径 | 开口 | 见证 | 承诺 | Prover | Verifier | Sumcheck 字节 | IPA 字节 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 逐点 | 0.720 | 29.426 | 1759.855 | 161.396 | 2,880 | 9,792 |
| Dense | 批量 | 0.852 | 36.265 | 789.899 | 84.408 | 2,880 | 5,184 |
| 低秩 | 逐点 | 0.086 | 19.299 | 590.349 | 81.644 | 2,304 | 7,488 |
| 低秩 | 批量 | 0.087 | 16.306 | 349.959 | 51.051 | 2,304 | 4,416 |

字节数按标量和压缩曲线点的编码大小计算，已知图布局的标识和外部封装另计。各行还有 320 B 张量承诺。Prover 列覆盖生成 Sumcheck 与开口，张量物化和承诺单列。当前实现采用进程内 proof 对象。

## 覆盖范围

上面的透明矩阵关系实验使用公开合成数据，公开求值和 IPA 折叠标量。[隐藏开口实验](HIDDEN_OPENINGS.md) 对共享张量和求值加盲，[承诺式矩阵图实验](PRIVATE_GRAPH.md) 将该原语接入 LoRA 的六条矩阵关系。完整单层的定点范围、舍入、冻结基座分支、SGD 和公开训练语句由 [Groth16 路径](../README.md) 覆盖。

