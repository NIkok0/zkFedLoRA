# P3.3.5 实验日志 · 2026-12-28

## 同机复测更新

[local128-replay01](repeats/local128-replay01/) 已完成 128 × 8 × 16。按 Dense、共享 Gram 顺序各预热 1 次、测量 4 次，全部验真。生成时间中位数为 19.050 s 和 16.910 s，验证为 1.959 ms 和 1.485 ms。旧跨机记录保留并排除。现有 35/36 组可同机比较，8 组复用、27 组新增。旧记录中 256 × 8 × 16 的 Dense 存活堆已超过本机总内存，下一台机器只需执行下方 **server256-01**，不必再跑 **server128-01**。以下保留原中断日志。

## 此前中断记录

**已手动停止，未新增计时。** 分支 `p335-boundary`，实验基线 [4a43784](https://github.com/NIkok0/zkFedLoRA/commit/4a43784950168744437f59b528325fe777f47b9b)。参数误差、激活误差上限各为 1/500。

## 停止时的断点

[主网格](grid.csv) 36 组均已完成两条路径的电路求解。35 组有双路径计时，含 8 组历史复用和 27 组新增。其中 34 组可同机比较，另 1 组标为 `cross_host`。详见 [分批计时](measured.csv)。

| 宽度 × 秩 × 客户端 | 现有记录 | 换机后要做的事 |
|---|---|---|
| 128 × 8 × 16 | 原 [Dense](prove-128-8-16-dense.json) 和 [共享 Gram](prove-128-8-16-shared.json) 跨机完成，不计算速度比 | 新批次先跑 Dense，再跑共享 Gram |
| 256 × 8 × 16 | 仅有 [共享 Gram](prove-256-8-16-shared.json)，Dense 缺失 | 在内存充足的同一台机器上串行重测两条路径，保留旧记录 |

本次在工作机上于 09:11 UTC 启动 128 × 8 × 16，09:13 UTC 按要求中断 Dense。进程退出码为 130，互斥锁已释放。仅生成批次元数据，未产生完整的 Dense 计时 JSON，共享 Gram 尚未启动。未提交空批次，原始数据和汇总均未改动。256 × 8 × 16 本次未启动。

工作机为 AMD EPYC 9V74，可见内存 9,967 MiB，Go 1.26.8，`GOMAXPROCS=4`、`GOMEMLIMIT=6000MiB`、`GOGC=100`。历史上 256 × 8 × 16 的 Dense 单独运行时存活堆已达 13,202 MiB，随后进程被终止。建议新机预留 32 GiB 可用内存，检查容器限额，实际峰值仍待测。

## 换机续跑

在 Linux 新机安装 Go 1.26.8 和 Python 3.10+。先确认没有其他实验进程。以下命令用于全新检出，已有仓库先切换至同名分支并执行 `git pull --ff-only`。若远端已有新批次，请先核对 [分批计时](measured.csv)，跳过已有同机计时的配置。

```bash
set -e
git clone --single-branch --branch p335-boundary https://github.com/NIkok0/zkFedLoRA.git
cd zkFedLoRA
D=experiments/utility/boundary
export GOMAXPROCS=4 GOGC=100
unset SCALE_SCREEN SCALE_ABLATE SCALE_HOLDOUT
python3 -u "$D/server.py" server128-01 128,8,16
python3 -u "$D/server.py" server256-01 256,8,16
python3 "$D/report.py"
```

每条路径先预热一次，再正式运行四次，均执行 Groth16 生成和验证。每臂通过后备份 `repeats/<批次名>/` 中的环境清单与已验证 JSON，成对后同步 `grid.csv` 和 `measured.csv`。推送前核对远端进度，避免强推。

同一机器和运行参数下可重复执行对应的 `server.py` 命令。已验证的路径会跳过，未写成 JSON 的路径从头开始。更换机器或运行参数时使用新的批次名。最终核对 `grid comparable 36`，并从 GitHub 拉取核验原始记录和汇总。详见[服务器运行说明](../../../utility/boundary/README.md)。
