# Decoder 的 LoRA rank 消融

完整 decoder 使用两个 token 位置、模型宽度 3、V 投影宽度 4。rank 从 1 扩到 2，token 窗口、冻结权重和 Q16 SGD 规则一致。rank 2 保留第一组因子，并加入一组非零因子。同一 rank 的三条矩阵路径使用同一份训练语句、见证、Merkle 路径与 Groth16 参数。

## 矩阵证明

| 形状 (行数, 宽度, rank) | Dense 逐点 (ms) | 低秩逐点 (ms) | 低秩批量 (ms) | Dense 逐点 (B) | 低秩逐点 (B) | 低秩批量 (B) |
|---|---:|---:|---:|---:|---:|---:|
| (2, 4, 1) | 122.1 | 77.8 | 53.1 | 12,268 | 9,868 | 7,404 |
| (2, 4, 2) | 125.5 | 96.5 | 61.8 | 13,068 | 11,468 | 8,620 |
| (8, 32, 1) | 1,346.0 | 442.0 | 272.7 | 23,468 | 17,868 | 13,868 |
| (8, 32, 2) | 1,607.4 | 578.7 | 324.5 | 24,268 | 19,468 | 15,084 |
| (8, 32, 4) | 1,543.1 | 622.0 | 391.5 | 25,068 | 21,068 | 16,300 |
| (8, 32, 8) | 1,652.5 | 801.1 | 477.5 | 25,868 | 22,668 | 17,516 |

同为逐点开口时，dense 与低秩的差异衡量矩阵图重排的收益。低秩逐点与低秩批量的差异衡量同张量多点开口合并的收益。宽度 32 下，rank 从 1 增至 8 时，低秩批量开口相对 dense 逐点的耗时降幅由 79.7% 降至 71.1%。

## 完整 decoder

约束数从 rank 1 的 802,774 增至 rank 2 的 809,778，增加 0.87%。每种 rank 的三条路径共用电路与可信设置。表中时间均为三次请求的中位数，峰值 RSS 为该 worker 在这些采样中报告的最大 `VmHWM`。

| Rank | 矩阵路径 | 证明请求 (s) | 矩阵阶段 (ms) | 验证 (ms) | 联合证明 (B) | 峰值 RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|
| 1 | Dense 逐点 | 5.381 | 113.5 | 54.6 | 13,180 | 2.05 |
| 1 | 低秩逐点 | 5.528 | 78.0 | 43.9 | 10,780 | 2.07 |
| 1 | 低秩批量 | 6.337 | 56.2 | 34.3 | 8,316 | 2.08 |
| 2 | Dense 逐点 | 5.991 | 131.7 | 53.5 | 13,980 | 1.96 |
| 2 | 低秩逐点 | 5.844 | 103.9 | 56.2 | 12,380 | 1.77 |
| 2 | 低秩批量 | 5.910 | 72.1 | 40.9 | 9,532 | 2.19 |

rank 2 的低秩批量开口相对 dense 逐点节省约 59.6 ms 矩阵时间，联合证明包缩小 31.8%。同组完整请求中位数相差 81 ms，两条路径各自的样本极差都超过 260 ms。rank 1 的低秩批量路径虽然矩阵阶段耗时更低，完整请求中位数仍高于另外两条路径，测得的 Groth16 证明生成阶段耗时也更高。当前单机小样本支持量化矩阵层和通信收益，端到端加速仍需在扩大 decoder 规模后测量。

同一个构建中的 Groth16 proof 均为 196 B。证明格式与语句负责同时绑定矩阵承诺、授权数据与 LoRA 更新。rank 2 的错误梯度在 Python 参考重算得到一致的 LoRA 更新后仍被 decoder 电路拒绝。实测也拒绝了错误开口策略、错误 rank 以及错误验证密钥。

## 回归

rank 1、rank 2 的 Go 测试和 7 项 Python 单元测试通过。rank 2 的两个常驻客户端跨两轮生成了 4 份通过验证的真实证明。错误 Merkle 路径被拒后，同一客户端继续生成有效证明。独立审计恢复了第二轮持久化状态，并拒绝篡改快照。

## 复现

在仓库根目录运行，需 Linux、Go 1.26.8+、Python 3.11+。每个构建使用自己的 decoder 可信设置。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-rank1" .)
(cd proof && go build -tags zkfed_rank2 -buildvcs=false -mod=readonly -o "$demo/zkfed-rank2" .)
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/matrixbench" ./cmd/matrixbench)
"$demo/zkfed-rank1" setup-decoder "$demo/keys1"
"$demo/zkfed-rank2" setup-decoder "$demo/keys2"
python3 -m zkfedlora.decoder_rank_bench --rank1 "$demo/zkfed-rank1" --keys1 "$demo/keys1" \
  --rank2 "$demo/zkfed-rank2" --keys2 "$demo/keys2" --matrixbench "$demo/matrixbench" \
  --output "$demo/decoder_rank"
GOMAXPROCS=4 python3 -m zkfedlora.decoder_store_smoke "$demo/zkfed-rank2" "$demo/keys2" --resident
~~~

## 实验口径

- 矩阵微基准测两行、宽度 4、rank 1/2，以及八行、宽度 32、rank 1/2/4/8。每个形状都比较 dense 逐点、低秩逐点、低秩批量开口，并核对三条路径的输出摘要。宽度 4 包含 decoder 的桥接 padding。
- 完整 decoder 在每个 rank 和 variant 下启动一个常驻 worker。一次预热后采集三条有效请求，校验每份证明。表中的请求延迟从 worker 收到请求前计至成功应答，密钥加载及独立验证分别记录。切换矩阵图或开口策略只改变联合证明中的矩阵部分，其余训练电路使用同一套 Groth16 参数。
- 通过固定 `ZKFED_DECODER_MATRIX` 为 prover 和 verifier 选择矩阵策略。用错误策略验证 dense 证明、用 rank 1 构建或验证密钥验 rank 2 证明，均应被拒绝。rank 2 的错误梯度用 Python 参考重新计算 LoRA 输出和承诺绑定，检查完整 decoder 能否拒绝该训练见证。
- 测试使用单机 CPU 和 `GOMAXPROCS=4`。RSS 从 Linux 进程状态采样。矩阵微基准与完整 decoder 使用各自的合成输入，试验核对两者的证明布局字节数。

[矩阵逐次数据](matrix_trials.csv) · [矩阵中位数](matrix_medians.csv) · [Decoder 逐次数据](decoder_trials.csv) · [Decoder 中位数](decoder_medians.csv) · [环境与参数摘要](environment.json)
