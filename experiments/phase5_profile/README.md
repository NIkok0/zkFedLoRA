# Phase 5 证明器剖析与 IPA 优化

隐藏多线性开口的 IPA 每轮需要折叠生成元。原实现分别计算两个标量乘法后相加。本轮改用 gnark-crypto 的 BN254 联合标量乘法，在每轮复用两次标量格式转换。两个乘法及其和仍计算同一个群元素，测试逐点与原公式比对，包含无穷远点和互为相反数的点。实验比较同一证明协议的两个 prover 实现。

## 复现

从本目录所在版本的仓库根目录运行。需要 Linux、Python 3.11+ 和 `proof/go.mod` 指定的 Go 工具链。基线提交已有同一套计时代码，并使用旧的生成元折叠。

~~~sh
demo="$(mktemp -d)"
git worktree add --detach "$demo/baseline" 6117c989d0c5f0d1fa52b6a97206b421d482bc07
(cd "$demo/baseline/proof" && go build -buildvcs=false -mod=readonly -o "$demo/matrixbench-baseline" ./cmd/matrixbench)
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/matrixbench" ./cmd/matrixbench)
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.phase5_profile \
  --baseline "$demo/matrixbench-baseline" --matrixbench "$demo/matrixbench" \
  --decoder "$demo/zkfed-proof" --keys "$demo/keys" --output "$demo/profile"
GOMAXPROCS=4 python3 -m zkfedlora.decoder_store_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

单机 CPU，`GOMAXPROCS=4`。每个配置预热 1 次并取 3 次测量的中位数。常规矩阵 A/B 计时关闭细粒度剖析，并交替执行两个版本。每次测量都验证 proof，跨版本和变体核对输出摘要，对同一变体的优化前后核对 proof 大小。CPU、并发设置和可执行文件、密钥的标识见 [environment.json](environment.json)。

## 矩阵证明

低秩批量开口基线中，生成元折叠占隐藏开口时间的 45.1% 和 53.5%，分别对应 `(8,32,2)` 和 `(8,64,2)`。优化后两组折叠中位数从 177.0 ms 降到 127.8 ms、从 355.6 ms 降到 249.9 ms。IPA 交叉项是剖析中另一个较大的开销。

| 形状 (行数, 宽度, rank) | 优化前 (ms) | 优化后 (ms) | 耗时下降 | Proof (B) |
|---|---:|---:|---:|---:|
| (8, 32, 2) | 414.0 | 352.5 | 14.8% | 15,084 |
| (4, 32, 2) | 292.2 | 280.6 | 3.9% | 13,868 |
| (16, 32, 2) | 619.6 | 538.8 | 13.0% | 16,300 |
| (8, 16, 2) | 275.4 | 233.7 | 15.1% | 13,740 |
| (8, 64, 2) | 675.7 | 552.0 | 18.3% | 16,428 |
| (8, 32, 1) | 374.0 | 337.0 | 9.9% | 13,868 |
| (8, 32, 4) | 501.7 | 424.8 | 15.3% | 16,300 |
| (8, 32, 8) | 618.1 | 529.6 | 14.3% | 17,516 |

Dense 逐点和低秩逐点的 prover 中位耗时分别下降 7.6%–18.6% 和 5.9%–14.5%。这里的百分比是同机样本中位数的差异，三个样本的波动可在原始 CSV 中查阅，尤其是较小形状。验证端复用同一实现，验证计时用于回归观察。

## 固定 decoder

| 阶段 | 中位耗时 |
|---|---:|
| Proving key 读取及反序列化 | 24.267 s |
| Groth16 求解及证明 | 8.266 s |
| 约束系统读取及反序列化 | 178.3 ms |
| 矩阵证明 | 81.9 ms |
| Decoder 见证及矩阵参数初始化 | 0.8 ms |
| 连接证明见证及 decoder 赋值 | 1.7 ms |
| Groth16 见证构建 | 0.2 ms |
| 证明包编码及写入 | 0.7 ms |
| 阶段之外的进程开销 | 67.7 ms |
| **证明总墙钟时间** | **32.179 s** |
| 验证总墙钟时间 | 49.7 ms |

Proving key 读取及反序列化占总时间的逐次比例中位数为 73.0%，Groth16 求解及证明占 25.7%，矩阵证明约占 0.22%。完整 proof 包为 8,316 B，prover 峰值 RSS 中位数为 1.59 GiB。下一轮优先在单机常驻 prover 中复用已校验的 proving key 与约束系统，并分别测首个请求、后续请求和常驻内存开销。

## 数据与计时口径

- [opening_trials.csv](opening_trials.csv) 和 [opening_medians.csv](opening_medians.csv) 记录两种低秩批量开口矩阵的细粒度计时。MLE 阶段包含展开查询点的权重及其合并。求值承诺 MSM 单独计时。检查见证列包括重算张量和求值承诺，掩码响应列包括相应的承诺和 IPA 初始向量 MSM。IPA 交叉项包含两次半长向量 MSM 和求值项的群运算。
- [matrix_trials.csv](matrix_trials.csv)、[matrix_medians.csv](matrix_medians.csv) 和 [matrix_comparison.csv](matrix_comparison.csv) 记录 8 个形状、3 种变体及 2 个版本。Matrix prove 从构建关系证明开始，到完成隐藏开口和编码为止。见证生成、张量承诺、验证及语句大小单列。
- [decoder_trials.csv](decoder_trials.csv) 和 [decoder_medians.csv](decoder_medians.csv) 记录优化后固定 decoder 的端到端计时。夹具为两位置、宽度 3、rank 1 的单步 Q16 SGD，包含已登记 token 校验。每次证明在独立进程中重新读取同一套已生成密钥。加载列合计读取和反序列化，Groth16 prove 列计入求解和证明。进程外计时的差额包括启停、日志及剖析输出。各列独立取中位数。

## 验证

`go test ./...` 和 7 项 Python 单元测试均通过。双标量乘法实现的两轮联邦回归共生成 4 份真实客户端证明，每轮接受 2 份有效提交并拒绝 1 份无效提交。并发写入每次只有一次发布生效，独立审计恢复了第二轮持久化状态并拒绝篡改快照。这是单机回归，多机联邦测试留待后续。
