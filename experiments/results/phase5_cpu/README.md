# Phase 5 单机 CPU 消融

三条矩阵路径使用同一份确定性的合成输入、BN254 标量域、承诺式 Sumcheck 和隐藏 IPA 开口。Dense 与低秩逐点开口用于量化低秩重排；低秩逐点和低秩批量开口用于量化同张量多点合并。每条实测路径都独立验过 proof。每个形状还交叉比对 adapter 前向贡献、A/B 梯度和 adapter 输入梯度贡献的见证摘要。

## 复现

在项目根目录运行，需要 Linux、Go 与 Python 3.10+。decoder 使用与端到端证明相同形状的可信密钥。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/matrixbench" ./cmd/matrixbench)
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.phase5_bench --matrixbench "$demo/matrixbench" --decoder "$demo/zkfed-proof" \
  --keys "$demo/keys" --output "$demo/phase5_cpu" --threads 4 --samples 3 --decoder-samples 3
python3 -m zkfedlora.decoder_store_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

以 8 行、宽度 32、rank 2 为基准，每次只改变一个维度。行数取 4、8、16；宽度取 16、32、64；rank 取 1、2、4、8，共 8 个形状。每个形状和变体在单独进程运行，变体顺序按形状轮换。每个配置预热 1 次、取 3 次测量的中位数；Go 进程并发度固定为 4。处理器与可用逻辑 CPU 记录在 [environment.json](environment.json)。

- [matrix_trials.csv](matrix_trials.csv) 保存每条实测矩阵 trial。关系阶段含 Sumcheck、终点乘法证明和相应的编码，开口阶段含隐藏 IPA；验证按相同边界分段。计时不含张量参数初始化。峰值 RSS 从独立 Go 进程的 `/proc/self/status` 中读取，同一配置的多行共享该值。 [Linux VmHWM 定义](https://man7.org/linux/man-pages/man5/proc_pid_status.5.html)
- [matrix_medians.csv](matrix_medians.csv) 保存分阶段中位数、prover 最小/最大值及 proof 字节数。公开语句的字节数另列。
- [decoder_trials.csv](decoder_trials.csv) 和 [decoder_medians.csv](decoder_medians.csv) 单独报告完整 decoder 的一次训练更新。在两位置、输入宽度 3、V 宽度 4、rank 1 下测量。Prove 和 verify 是独立进程的墙钟时间，含相应的文件 I/O、参数读取、矩阵证明和 Groth16；安装或生成密钥耗时另计。RSS 由各自进程通过同一 `VmHWM` 口径报告。

矩阵扫描计入有限域 LoRA 关系与认证开口。decoder 证明另含已登记 token、Q16 范围、舍入和 SGD。两个表的算术与计时边界分别保留。单机短跑用于定位当前实现的成本来源。

## 首组消融

基准形状为 8 行、宽度 32、rank 2。时间为毫秒，峰值 RSS 为 KiB。

| 方案 | 见证 | 承诺 | 关系证明 | 开口 | Prover | Verify | Proof B | 峰值 RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense 逐点 | 0.830 | 25.611 | 24.569 | 1746.256 | 1770.824 | 161.474 | 24,268 | 11,104 |
| 低秩逐点 | 0.086 | 13.839 | 19.339 | 540.766 | 561.290 | 81.815 | 19,468 | 10,900 |
| 低秩批量 | 0.085 | 14.078 | 18.746 | 345.042 | 369.063 | 59.221 | 15,084 | 10,844 |

同为逐点开口时，低秩重排将 prover 中位数从 1770.8 ms 降到 561.3 ms。在低秩图上，批量开口再减少 34.2% prover 时间与 22.5% proof 字节数。各时间列分别取中位数。低秩批量版的开口中位数相当于总 prover 中位数的约 93.5%。

## 全扫描

- 同为逐点开口时，8 个测试形状的 dense prover 中位数是低秩版的 **1.85–5.24 倍**。
- 在同一低秩图上，批量开口使 prover 中位数减少 **24.3–40.9%**，proof 字节减少 **22.0–23.1%**。
- 低秩批量的开口中位数占 prover 中位数的 **92.0–96.3%**。下一轮 profiling 可先拆开隐藏开口内部的向量计算和 IPA 折叠。
- 本次矩阵进程峰值 RSS 为 **9.8–11.6 MiB**，该扫描范围内各方案的 RSS 相互重叠。

## 完整 decoder 联合 proof

| 生成中位数 | 验证中位数 | 生成峰值 RSS 中位数 | 验证峰值 RSS 中位数 | 矩阵 proof B | Groth16 proof B | Bundle B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36.397 s | 53.210 ms | 1,663,436 KiB | 13,168 KiB | 7,404 | 196 | 8,316 |

三次生成耗时在 35.914–39.098 s 之间。该数据对应固定小 decoder 的完整 CLI，包含证明密钥加载，需结合矩阵消融的不同形状和计时边界解读。两轮联邦回归重新生成四份真实 proof，并通过并发结算、跨轮恢复、审计与快照篡改拒绝检查。

