# 共享张量的隐藏批量开口

用同一向量承诺认证多个公开 MLE 点的**隐藏求值**。验证者需要张量承诺、顺序固定的坐标和求值承诺、公开上下文摘要，以及证明字节。证明器持有张量和盲因子。这个模块可复用在共享 U、V 的生产端和消费端。

## 协议

设 $a$ 是长度为 2 的幂的向量，$\chi(z_j)$ 是第 $j$ 个 MLE 点的公开权重。采用加法群记号，$G_i,Q,H,J$ 从互相区分的标签经 hash-to-curve 得到。张量承诺为 $C=\langle a,G\rangle+rH$。第 $j$ 个求值承诺为 $D_j=\langle a,\chi(z_j)\rangle Q+s_jJ$。盲标量由系统随机源生成。

1. 在 transcript 写入上下文、向量长度、$C$ 和按顺序列出的全部 $(z_j,D_j)$，然后派生 $\rho$。计算 $b=\sum_j\rho^j\chi(z_j)$ 和 $D=\sum_j\rho^jD_j$。
2. 证明器采样全新的均匀掩码向量 $m$ 和掩码盲因子 $u,v$，写入 $M_C=\langle m,G\rangle+uH$ 和 $M_D=\langle m,b\rangle Q+vJ$，再派生挑战 $e$。
3. 令 $w=m+ea$、$r'=u+er$ 和 $s'=v+e\sum_j\rho^j s_j$。证明器公布 $r'$、$s'$、$y=\langle w,b\rangle$，以及 $C'=M_C+eC-r'H$ 对掩码向量的 IPA。验证者检查 $M_D+eD=yQ+s'J$，再验证 $C'$ 的公开向量内积关系。
4. IPA 的 transcript 绑定上述信息和 $C'$。序列化携带四字节版本标记 ZHO1、两个掩码点、三个响应标量、折叠点及最终标量。解析使用期望向量大小，拒绝尾随数据及非规范点或域元素编码。

掩码层的模拟思路是先挑选均匀的 $w,r',s'$ 和挑战 $e$，再由两个等式反推掩码点，并对 $w$ 生成同样的 IPA。这样解释了为什么内层可使用公开内积协议，而公开的评估值是掩码响应。该论证依赖 Fiat–Shamir 随机预言机建模和生成元间离散对数关系未知。覆盖范围是这个开口原语的实现与测试，完整组合协议仍需要健全性与零知识证明分析。

## 运行与复现

从项目的 proof/ 目录运行：

~~~sh
go test -buildvcs=false -mod=readonly ./...
go run -buildvcs=false -mod=readonly ./cmd/matrixbench \
  -shared-openings -n 8 -d 32 -r 2 -repeats 5
~~~

Go API 入口在 opening/hidden.go。先创建对应张量长度的 HiddenParameters，然后使用 CommitVector 和 CommitEvaluation 构造承诺。Prove 的输入是 HiddenStatement 和私有 HiddenWitness，输出是 proof 字节。Verify 只读 HiddenStatement 和 proof 字节。测试使用独立生成的验证参数对象，检查多次证明随机化、绑定的上下文与声明顺序、承诺篡改、抵销的求值改动以及畸形编码。

## U/V 的单次 CPU 实验

使用前一轮合成图生成的同一组查询点。每个张量有三次开口。$n=8,d=32,r=2$，每个共享张量长度为 16。Intel Xeon Platinum 8573C，预热一次后每组运行五次，耗时取中位数。

| 开口 | 策略 | Commit (ms) | Prove (ms) | Verify (ms) | Proof (B) | 承诺 (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 透明 | 逐点 | 1.123 | 39.772 | 11.575 | 1,728 | 64 |
| 透明 | 每张量批量 | 1.110 | 14.368 | 3.670 | 576 | 64 |
| 隐藏 | 逐点 | 2.105 | 61.094 | 14.783 | 2,712 | 256 |
| 隐藏 | 每张量批量 | 2.276 | 23.869 | 5.002 | 904 | 256 |

隐藏开口的 proof 字节数来自实际编码。透明基线使用进程内证明对象，按压缩点和规范域元素计算字节数。承诺列包含张量承诺和隐藏版本的求值承诺。公开坐标、外部消息封装、Sumcheck、见证生成与参数初始化另计。计时覆盖 U/V 两个张量。

## 计算图边界

现有透明 Sumcheck 会公开多项式消息及终点求值。该基准用这些消息确定一致的实验查询点。隐私性质只适用于独立调用的隐藏开口协议。要把原语接进 LoRA 图，需要让零知识 Sumcheck 用已承诺的终点消费同一组求值承诺，并把承诺、范围检查与定点训练状态绑定在一个验证流程中。完整单层仍可用 [Groth16 基线](../README.md) 验证。

