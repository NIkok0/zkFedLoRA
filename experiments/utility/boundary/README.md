# P3.3.5 · Dense 与共享 Gram 的性能交叉边界

[主网格](../../results/utility/boundary/grid.csv) · [分批计时](../../results/utility/boundary/measured.csv) · [数据来源与断点](../../results/utility/boundary/README.md)

以宽度 64、128、256，秩 2、4、8 和客户端数 2、4、8、16 组成 36 个配置。两条路径均用 BN254 Groth16，参数和激活误差上限各为 1/500。新增测量使用等权、Q16 的可复现合成因子和 low8 度量。只需 CPU、Linux、Python 3.10+ 和 [Go 工具链](../../../proof/go.mod)，首次构建需下载 Go 模块。以下命令均从仓库根目录执行。

## 服务器同机复测

当前优先测量 256 × 8 × 16。128 × 8 × 16 之前跨环境续跑，也需要同机复测才能判断交叉点。每个命令自动编译对应的宽度和秩，按 Dense、共享 Gram 的顺序串行启动独立进程。前一进程退出后再开始下一条路径。每条路径预热一次，然后执行四轮生成、序列化、反序列化与验证。验证通过后写入 JSON。脚本在同一检出目录内加互斥锁。

```bash
set -e
D=experiments/utility/boundary
export GOMAXPROCS=4
python3 -u "$D/server.py" server256-01 256,8,16
python3 -u "$D/server.py" server128-01 128,8,16
```

- 先检查主机和容器的内存限制、当前可用内存及其他负载。256 × 8 × 16 的 Dense 进程在旧环境已达到 13,202 MiB 存活堆并遭终止。建议预留 32 GiB 主机内存，实际峰值待测。脚本会拦截可见内存容量低于已观测堆大小的该项任务。GOMEMLIMIT 是 Go 的软目标，服务器入口沿用环境设置，缺省为 off。
- 同一命令可断点续跑。程序按批次保存配置、主机标识摘要、CPU、二进制摘要、Go 版本与线程设置。环境或程序发生变化时请使用新批次名。完成的路径会校验并跳过，中途退出的路径从 Setup 重新开始。
- 上传范围为 `experiments/results/utility/boundary/repeats/<批次名>/` 下的 manifest.json 与两份通过验证的 JSON，以及同级结果根目录中的 grid.csv 和 measured.csv。历史原始记录保留。程序只保存计时与验证状态，未归档密钥和证明二进制。
- 新环境可以先在临时检出目录执行 `python3 -u "$D/server.py" smoke 64,2,2` 检查完整流程。该目录仅供测试。

## 复算与判读

```bash
D=experiments/utility/boundary
python3 -m unittest discover -s "$D"
python3 "$D/report.py"
```

每个批次单独计算共享 Gram 和 Dense 的生成时间中位数之比。小于 0.95 记为共享 Gram 领先，大于 1.05 记为 Dense 领先，其余为接近。该区间是描述性敏感性带。验证耗时另列，初始化和编译时间只进入原始记录。含多批次的形状在主网格只计一次。已知跨环境批次标为 `cross_host`，保留两侧中位数，留空胜负、比值和胜出次数。分臂串行测量仍可能受顺序和负载变化影响。

历史记录来自 P3.3.4 字节模型的同形状真实训练计时和早期合成测试。64 × 8 在 10 与 11 个客户端的补测属于网格外复测。结构扫描只执行 R1CS 编译和求解，单臂完成或仅有扫描记录的配置计为 pending。复算程序检查计时、形状、轮次、约束与 FFT 域，原始记录的密码学验证在测量时进行。

## 批量续跑与单项测试

```bash
D=experiments/utility/boundary
BINS=$(mktemp -d)
python3 "$D/run.py" "$BINS" build
python3 -u "$D/resume.py" "$BINS"
```

批量入口只跳过已有可比较批次的配置。`grid measured` 统计双路径计时覆盖，`grid comparable` 按形状去重并排除只有跨机计时的配置。历史记录保留。优先 128 × 8 的 8 和 16 客户端配置，再测其余缺项。

总约束数不超过 320 万时交替运行两条路径，第二个参数可调整划分点。大形状和跨机补测均按 Dense、共享 Gram 顺序分进程执行。`resume.py` 和 `run.py … prove` 将分臂记录保存到 `repeats/auto-<宽度>-<秩>-<客户端数>-<环境摘要>/`。相同配置、机器、二进制和运行参数可复用该目录已验证的一臂，条件变化则新建批次。手动指定过批次名时用 `server.py` 和原名续跑。运行前清除 SCALE_SCREEN、SCALE_ABLATE 和 SCALE_HOLDOUT。

```bash
python3 "$D/run.py" "$BINS" scan
python3 "$D/run.py" "$BINS" paired 64,8,10 64,8,11
python3 "$D/run.py" "$BINS" prove 128,8,16
```
