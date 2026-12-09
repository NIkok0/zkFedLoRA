# Decoder 宽度消融

完整 decoder 固定两个 token 位置、LoRA rank 2、四词词表、FFN 隐层宽度 2 和 Q16 SGD。模型宽度由 3 扩到 8，V 投影由 4 扩到 8。已有权重块保留，扩展的坐标使用确定性的非零 Q16 权重。注意力仍读取原来的两个 Q/K 坐标。两个宽度使用同一合成 token 窗口。

## 矩阵证明

| V 投影宽度 | Dense 逐点 (ms) | 低秩逐点 (ms) | 低秩批量 (ms) | Dense 逐点 (B) | 低秩逐点 (B) | 低秩批量 (B) |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 135.7 | 104.4 | 68.2 | 13,068 | 11,468 | 8,620 |
| 8 | 240.3 | 163.8 | 91.1 | 16,268 | 13,068 | 9,964 |

低秩批量相对 dense 逐点的矩阵阶段耗时降幅由 49.7% 增至 62.1%。每个宽度的三条路径输出摘要一致。

## 完整 decoder

宽度 3 的电路有 809,778 条约束，宽度 8 有 1,325,442 条，增长 63.7%。两个 worker 的高水位分别为 2.22 GiB 和 3.88 GiB。下表时间为各策略三个测量样本的中位数。

| 模型宽度 | 矩阵路径 | 完整请求 (s) | 矩阵阶段 (ms) | 验证 (ms) | 联合证明 (B) |
|---|---|---:|---:|---:|---:|
| 3 | Dense 逐点 | 6.460 | 138.9 | 64.2 | 13,980 |
| 3 | 低秩逐点 | 6.664 | 112.4 | 63.7 | 12,380 |
| 3 | 低秩批量 | 6.501 | 73.7 | 42.5 | 9,532 |
| 8 | Dense 逐点 | 11.511 | 239.0 | 81.0 | 17,436 |
| 8 | 低秩逐点 | 10.809 | 144.4 | 62.4 | 14,236 |
| 8 | 低秩批量 | 10.936 | 104.5 | 51.9 | 11,132 |

宽度 8 下，低秩批量相对 dense 逐点的矩阵阶段中位耗时下降 56.3%，联合证明包缩小 36.2%。

| 宽度 8 测量区组 | 矩阵阶段差值 (ms) | 完整请求差值 (ms) |
|---|---:|---:|
| 1 | +134.4 | −156.5 |
| 2 | +130.0 | −207.6 |
| 3 | +143.5 | +721.9 |

差值为同一测量区组的 dense 逐点减低秩批量。每个区组的矩阵阶段都有收益。完整请求差值随区组改变正负，Groth16 在求解后的证明生成阶段仍花费约 10 秒。当前数据可支撑矩阵时间和通信量的收益，端到端耗时应继续用同区组差值评估。

## 回归

Go 和 Python 单元测试通过。两个宽度的前向、梯度和更新均通过 Python 参考校验。完整证明的独立验证拒绝了错宽度语句和错矩阵策略。宽度 8 的两个常驻客户端跨两轮提交了 4 份通过验证的证明。错误 Merkle 路径被拒后，客户端仍可继续生成合法证明。独立审计恢复了第二轮状态并拒绝篡改后的快照。

## 复现

在仓库根目录运行，需 Linux、Go 1.26.8+、Python 3.11+。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -tags zkfed_rank2 -buildvcs=false -mod=readonly -o "$demo/zkfed-width3" .)
(cd proof && go build -tags zkfed_rank2,zkfed_width8 -buildvcs=false -mod=readonly -o "$demo/zkfed-width8" .)
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/matrixbench" ./cmd/matrixbench)
"$demo/zkfed-width3" setup-decoder "$demo/keys3"
"$demo/zkfed-width8" setup-decoder "$demo/keys8"
python3 -m zkfedlora.decoder_width_bench --narrow "$demo/zkfed-width3" --narrow-keys "$demo/keys3" \
  --wide "$demo/zkfed-width8" --wide-keys "$demo/keys8" --matrixbench "$demo/matrixbench" \
  --output "$demo/decoder_width"
GOMAXPROCS=4 python3 -m zkfedlora.decoder_store_smoke "$demo/zkfed-width8" "$demo/keys8" --resident
~~~

## 实验口径

- Python 参考从导出的合成模型参数和登记 token 重算输入、投影前向、中间 decoder 计算以及 V 梯度，再核对 A/B 梯度、输入梯度和更新结果。
- 矩阵微基准固定两行和 rank 2，比较投影宽度 4、8。每个形状独立核对三条路径的输出摘要。完整 decoder 也核对矩阵证明的字节布局。
- 每个宽度保留一个常驻 worker，使用一套 Groth16 参数和同一份训练见证。三条路径各预热一次。每个测量区组每条路径运行一次，轮换执行顺序。每份联合证明都由独立 verifier 验证。表中完整请求时间含见证、矩阵和 Groth16，密钥加载与验证另计。
- 单机 CPU，`GOMAXPROCS=4`。每次证明结束后从 Linux 进程状态读取 RSS。每个宽度只启动一个 worker，`VmHWM` 是该进程从启动开始的累计高水位。

[矩阵逐次数据](matrix_trials.csv) · [矩阵中位数](matrix_medians.csv) · [Decoder 逐次数据](decoder_trials.csv) · [Decoder 中位数](decoder_medians.csv) · [环境与参数摘要](environment.json)
