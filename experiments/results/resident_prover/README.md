# 常驻 decoder prover

联邦客户端可在多个本地步骤或轮次之间保留同一 prover 进程。启动时从一套可信 setup 产物读取并反序列化 `circuit.bin` 和 `pk.bin`。每个任务使用当轮的新输入、见证和证明随机性，再由现有 `verify-decoder` 或联邦轮次 verifier 验证。

## 使用

从客户端启动 `zkfed-proof serve-decoder-prover KEYS`，由具备本地文件权限的调用端持有管道。程序就绪时向 stdout 输出一行 `{"ready":true}`，随后顺序处理每行一个 JSON 对象。每个对象包含 `statement`、`witness`、`membership`、`bundle` 四个路径。调用方使用独立的输出路径，在收到 `{"ok":true}` 后提交证明。请求错误返回 `{"error":"..."}`，该进程可继续处理下一行。gnark 日志在 stderr，stdin 到达 EOF 后退出。

可选的 `variant` 字段为单条请求选择矩阵策略，支持 `dense-per-point`、`low-rank-per-point` 和 `low-rank-batched`。验证端通过受信任的 `ZKFED_DECODER_MATRIX` 配置选择对应策略。在 Python 接口中用 `prover.prove(..., variant="low-rank-batched")` 指定。

~~~python
from pathlib import Path

from zkfedlora.resident_prover import resident_decoder_prover

with resident_decoder_prover(Path("/path/to/zkfed-proof"), Path("/path/to/keys")) as prover:
    for step in (Path("step-1"), Path("step-2")):
        prover.prove(step / "statement.bin", step / "witness.json",
                     step / "membership.json", step / "decoder.bin")
~~~

## 单机 CPU 对照

两种模式使用同一 Go 可执行文件、同一套参数和相同的固定 decoder 训练输入。夹具为两位置、宽度 3、rank 1 的单步 Q16 SGD。单机设置 `GOMAXPROCS=4`。先用一次一次性 CLI 预热，然后交替运行一次性 CLI 和常驻模式。每个常驻进程连续提交 3 次请求，共 3 个进程。每份 proof 都由单独的 verifier 进程验证，并核对语句摘要和 proof 字节数。

| 操作 | 样本数 | 中位耗时 |
|---|---:|---:|
| 一次性 CLI，进程启动至 proof 写入并退出 | 3 | 36.84 s |
| 常驻进程启动至就绪 | 3 | 24.48 s |
| 常驻进程就绪后的首请求 | 3 | 8.50 s |
| 常驻进程启动加首请求 | 3 | 33.17 s |
| 常驻进程后续请求 | 6 | 5.96 s |

后续请求相对一次性 CLI 的耗时中位数约为 **0.16 倍**，即 **6.19 倍加速**。启动加首请求按每个进程配对相加，再取中位数。各次请求的证明包均为 **8,316 B**。

常驻进程刚就绪时 RSS 中位数为 **0.64 GiB**，首请求结束后为 **1.59 GiB**，后续请求结束后为 **1.90 GiB**。RSS 在返回成功应答后立即采样，包含尚未被回收的临时分配。后续请求处观测到的最高进程 RSS 高水位为 **2.20 GiB**，一次性 CLI 的峰值 RSS 中位数为 **1.58 GiB**。本实验每个进程仅执行 3 次请求，长期内存水平需要另测。

原始数据和环境记录见 [请求样本](proof_trials.csv)、[启动样本](startup_trials.csv)、[请求中位数](proof_medians.csv)、[启动中位数](startup_medians.csv) 和 [环境与参数摘要](environment.json)。
同一进程处理 30 次请求的稳定性、尾延迟和阶段剖析见 [常驻 prover 长跑](../resident_longrun/README.md)。

## 复现与联邦回归

在仓库根目录运行，需要 Linux、Go 1.26.8+、Python 3.11+。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.resident_bench --executable "$demo/zkfed-proof" \
  --keys "$demo/keys" --output "$demo/resident_prover"
GOMAXPROCS=4 python3 -m zkfedlora.decoder_store_smoke "$demo/zkfed-proof" "$demo/keys" --resident
~~~

回归为两个客户端分别启动一个 worker，跨两轮复用已加载的 CS 和 proving key。先向其中一个 worker 提交错误的私有 Merkle 路径，检查它拒绝请求且未写出证明，再继续正常提交。两轮分别做准入和聚合，并用独立审计进程检查持久化状态。

本次回归中，两轮各接受 2 份真实客户端证明并拒绝 1 份无效提交。并发写入仅有一次生效，独立审计恢复了第二轮状态并拒绝由篡改快照引起的状态偏差。Go 和 7 项 Python 单元测试均通过。
