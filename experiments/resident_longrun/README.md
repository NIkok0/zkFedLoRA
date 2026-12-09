# 常驻 decoder prover 长跑

一个本地进程加载一次 proving key 和约束系统，轮换三个合法训练见证。夹具沿用两位置、宽度 3、rank 1 的单步 Q16 SGD。第 15 次有效请求后提交一个篡改私有 Merkle 路径的请求，随后继续提交有效请求。每份证明在独立进程里验证，使用现有 verifier、授权计划和验证密钥。

## 实测结果

单机 CPU，`GOMAXPROCS=4`。启动耗时 22.41 秒。30 份有效证明全部通过独立验证，联合证明包均为 8,316 B。中途的错误请求在 151.1 ms 内被拒绝，未写出证明包。紧接着提交的第 16 份有效证明通过验证。

| 请求范围 | 样本数 | P50 | P95 |
|---|---:|---:|---:|
| 全部有效请求 | 30 | 5.97 s | 6.84 s |
| 首次之后的有效请求 | 29 | 5.96 s | 6.50 s |

| 阶段（首请求之后） | 耗时中位数 | 逐请求占比中位数 |
|---|---:|---:|
| Groth16 求解后的证明生成 | 5.247 s | 87.8% |
| Groth16 约束求解（含承诺 hint） | 632.6 ms | 11.1% |
| 矩阵证明 | 57.7 ms | 0.97% |

约束系统和 proving key 加载后的 RSS 为 0.66 GiB。第 1–10、11–20、21–30 条有效请求结束时的 RSS 中位数分别为 1.80、1.72 和 2.01 GiB，全程峰值为 2.08 GiB。末次验证后空闲 10 秒，RSS 为 2.00 GiB。当前观测限于单次 30 请求运行，后段 RSS 高于前段。

扩大 rank 时，应同时报告矩阵阶段的直接收益和完整 decoder 的请求耗时。完整请求主要由 Groth16 证明生成决定，此后应在各 rank 记录约束数、求解、求解后证明生成、proof 字节数和 RSS。

## 复现

在仓库根目录运行，需要 Linux、Go 1.26.8+、Python 3.11+。可用原实验的同一套 decoder 参数。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.resident_longrun --executable "$demo/zkfed-proof" \
  --keys "$demo/keys" --output "$demo/resident_longrun"
~~~

## 计时和内存口径

- 每次证明从客户端发送请求到收到应答，独立验证时间另计。启动时间从创建进程到收到就绪应答。P95 使用最近秩，单独报告首请求之后的样本。
- Decoder 阶段来自现有 `ZKFED_PROFILE_DECODER=1`。脚本按请求在 stderr 读取一段日志。gnark v0.16.5 的 BN254 solver 用 `constraint system solver done` 报告求解耗时，含求解期间运行的承诺 hint。Groth16 用 `prover done` 报告求解完成之后的证明生成耗时。两者与外层 Groth16 时间之间的差额单列。
- 一次请求应答后立即读取 worker 的 `VmRSS` 和 `VmHWM`，分别用于当前 RSS 和进程峰值记录。末次成功请求验证后，再空闲 10 秒采一次。证明期间的分配和 Go 运行时回收都会影响 RSS。
- 原始 stderr 仅供本地解析，发布的结果只含耗时、RSS、合成夹具编号和证明大小。 [逐请求数据](requests.csv) · [统计汇总](summary.json) · [实验环境及参数摘要](environment.json)
