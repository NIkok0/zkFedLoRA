# 固定阈值补充验证

所有数值实验使用原始量化乘积等权均值与每项 1/500 的验收规则。源版本固定为 [2dfa506](https://github.com/NIkok0/zkFedLoRA/commit/2dfa50644d0e761c9b35c0b34572df8308c9397e)。每项独立串行执行。只归档指标、摘要及脚本。

## F · 不加载模型的公开复验

从仓库根运行，使用全新检出、Go 1.26.8 和已固定的 Go 模块。信任起点为上述提交中的验证密钥指纹和初始记录。使用原 gnark 实现，复验所有证明链接与公开输入，无需下载训练资源。[结果](../../results/utility/release_audit/public.json)中的计时仅含新进程内每份证明首次调用 Verify，排除负例、解码与启动。每次返回结果前，固定版本的 Go 验证器都必须拒绝轮次状态替换和度量承诺置零。每条记录对应一份序列化证明。复验不新增证明，不对训练真实性或外部授权作出结论。

```bash
set -e
export GOMAXPROCS=4
D=experiments/utility/release_audit
R=experiments/results/utility/release_audit
B=$(mktemp -d)
git worktree add --detach "$B/source" 2dfa50644d0e761c9b35c0b34572df8308c9397e
mkdir "$B/bin"
(cd "$B/source/proof" && go mod download && go mod verify)
python "$B/source/experiments/utility/verified/build.py" "$B/bin/worker"
python "$B/source/experiments/utility/transfer/build.py" "$B/bin"
python "$D/public.py" "$B/source" "$B/bin" "$B/log"
```

## B–D、G · 新结果产生前固定的分析方案

- B/C 在 P3.3.2 原 48 轮上核对客户端、校准、原有各规则及推进状态。以原样下发、零矩阵、直接 SVD、加权端点、因子平均为新增对照。对原 96 个投影比较 0、3、7、15、31 个中点加两个端点，区分候选池与端点、浮点与整数排序。分母固定，零分母记缺失。针对 33209 第一轮价值投影，用整数惯性计数校验秩 8 尾能量下界；若界不够则标明未决。
- D 固定候选与原校准。原定每组 64 篇，运行前按一级标题清点发现 WikiText-2 raw 的 test 只有 62 篇，其中 0 起编号的第 28 篇正文只有 72 个字符，无法提供规定的 token 窗口。在任何效用计量前排除该短文，匹配 61 个新 TinyStories 故事与 61 篇测试文章，使用相同分词器、每篇第 33 至 41 个 token。新故事排除原窗口清单的故事及摘要，异域按文章去重。统一以 33500 洗牌。报告归一化共同输入下的误差及端到端 KL、绝对 NLL 差，所有失败候选保留。距离上界在 101 个等间隔混合权重中取最小谱范数，不能据此概括全部分布。
- G 另抽 12 个未筛选种子 33501–33512，使用与 B–D 互斥的新训练故事和独立的 64 个校准窗口。每种子 4 轮，4/11/4/11 客户端，先复用原方案每客户端两步，另设四步压力组，前两步共用相同输入。两组都从同一初始化开始，轨迹分开。按整数分子选择，秩 8 起逐投影尝试至 12，任一仍失败就停该种子，不替换。每条轨迹仅自适应更新参与推进。主指标为完成率、同秩折中与重试次数，分组给出按种子配对的统计。此项只验证数值可行性，不生成新证明。
- E 预设三臂同见证计时。形状按宽度、容量、客户端数排列，选择 64×4×2、128×2×2、64×8×10 和 64×8×11。各臂预热一次，6 个正式样本采用三臂的全部 6 种排列，按固定种子 33500 打乱，单进程串行处理。若内存不足，按臂分进程的结果另列。汇总中位数、配对时间比、样本范围与约束差，保留逆向结果。另列逐一剔除一个配对测量后的中位数范围，描述单次测量的影响。对六组配对时间比枚举全部 46,656 种有放回重抽样，报告中位数的 2.5% 与 97.5% 分位数。该描述性区间以同批六组观察为条件，无法覆盖换机差异或负载漂移。

## H · Pythia-1B 单投影预检

在查看实测结果前固定为 [EleutherAI/pythia-1b](https://huggingface.co/EleutherAI/pythia-1b/tree/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2) 第 16 层注意力输出映射，全层 2048 × 2048。冻结模型，仅对该层添加秩 2 的两个 Q16 因子。两客户端各两个本地步，16 个预测目标，交叉熵求和，梯度范数上限 0.25、SGD 步长 0.05。种子 33601 取 20 个互异窗口，前四个训练，再八个校准、最后八个测预测效用。只做 1 轮。17 次加权投影用右侧 QR 基降维，在四维子空间求解加权特征问题。通过后才生成共享 Gram 证明，独立进程复验。报告单层单例，不能外推整模成本。模型、校准开口和私有因子不进入仓库。

使用临时 Go overlay，仅额外编译 d=m=2048、n=2、秩 2、等权的共享 Gram 双误差关系。原构建和既有密钥不变。逐元素有 |R| ≤ 2^65，P ≤ 2^152，|XR| ≤ 2^104，Q ≤ 2^222，F < 2^223，L < 2^71。D=2^66，能整除宽度。参数比较沿用随宽度增长的位长；激活比较非负差小于 2^126，负差绝对值小于 2^241，均可按附录 A 的 248 位分解判读。整数预检分块累加全层平方和，并与 Gram 结果逐项精确比较。Dense 的范数计算本身约需 6,300 万次乘法，本机不安排该大形状，无法给出大模型同形状加速比。

## 串行重放

Linux x86-64，AMD EPYC 9V74，约 9.7 GiB，Go 1.26.8，Python 3.12.16，NumPy 2.3.5，CPU PyTorch 2.10.0、Transformers 4.57.6、PyArrow 25.0.1、SciPy 1.17.0 和 SymPy 1.14.0。运行时启用 Python 断言。模型与语料按[原清单](../../results/tinystories_alignment_long_horizon/environment.json)校验，WikiText 从[固定版本](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)获取，文件名改为 `wiki.parquet`。资源根目录还需 `tiny-stories-1m/` 和用于 H 的 `pythia/`，后者放上面固定版本的配置、分词器、模型权重。所有权重和优化器状态均留在工作机。

[实验结果与判读](../../results/utility/release_audit/README.md)收录分组结论。仅复算公开记录时，从仓库根目录依次执行以下命令。前三步需要 Python、NumPy 和 SciPy，无需模型，不会触发新计时。最后一步以本地 Go 环境重编译验真器，复验大模型单投影，要求安装已固定的模块。

```bash
set -e
D=experiments/utility/release_audit
python "$D/check.py"
python "$D/report.py"
python "$D/three.py" --report-only
python "$D/wide.py" check
```

从头重放建议使用独立检出，将该副本的 `experiments/results/utility/release_audit/` 改指向空目录。先运行上面的公开复验步骤获取 `$B/bin/worker`。每项完成后再启动下一项，示例如下。

```bash
set -e
export PYTHONPATH="$PWD" T=/path/to/assets CACHE334="$B/base334"
export GOMAXPROCS=4 GOGC=100 GOMEMLIMIT=6000MiB
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p "$R"
python -u "$D/controls.py" "$B/bin/worker"
python "$D/verify_rank.py"
python -u "$D/transfer_controls.py"
python -u "$D/fresh.py"
python "$D/check.py"
python "$D/report.py"
python -u "$D/three.py"
python -u "$D/wide.py"
# 已有 H 归档时仅需 Go、Python 和 NumPy
python "$D/wide.py" check
```

- `controls.py` 逐轮保存，连续记录不含原文和因子。重建共同状态时按原种子重放已完成前缀。原始 48 轮的 9 个候选策略都参与三组效用测量。两个投影分开算误差，两者通过才算整轮通过。`new`、`wiki` 为追加留出集，均不参与模型选择或度量构建。使用原同一模型及分词器，按域报告结果。
- 接收端仅使用两投影的二进制文件、公开记录与密钥，独立进程重算固定容量候选摘要。文件逐投影按小端格式存三个 uint32（种子、轮、秩），再按行优先存补齐到 9 的 A、B 共 1,152 个 int32。原生摘要工作进程用零占位计算客户端摘要后丢弃，仅提取候选摘要。`digest_rpc_ms` 包含占位与进程通信耗时。`verify_rpc_ms` 包括授权验证、公开验真和工作进程自带的两种负例。`total_ms` 从读取本地文件到推进接收端内存状态，不含网络或另测的拒绝控制。实际客户端训练与授权服务仍在信任边界外。
- `search.py` 记录各检查点的估计下界、候选间距、整数排序和累计诊断耗时，耗时包含诊断本身。`rounding.csv` 按提案计数，包含同一编码的重复提案，不能将其当成独立样本。
- `certificate.py` 将指定权重下的 $T^\top M_wT$ 写成整数对称矩阵除以公共正分母。浮点数只用于提出前八个特征值的上端点。对第 $j$ 个端点 $b_j$，用无分数消元和顺序主子式符号，验证严格大于 $b_j$ 的特征值至多有 $j-1$ 个。矩阵迹减这八个上界之和，除以公共分母即为尾能量下界。`verify_rank.py` 重新训练该轮，以独立的稠密矩阵运算形成整矩阵，再对平移后的特征多项式用笛卡尔符号法则复核各计数。不需要相信浮点 SVD 或二分的精度。复核需公开模型资产，归档未披露私有因子。
- `transfer_controls.py` 在独立缓存重建三个字节基座并逐项比对已发布权重和训练记录。每个不同投影只计一次，原始对照仅测误差。`fresh.py` 按种子和本地步数断点保存，完成率区间为 95% Clopper–Pearson，固定秩联合减参数优先的差值区间为 10,000 次种子配对重抽样的百分位数。两种本地步数分表，所有组只做描述性比较。
- `three.py` 每形状单进程常驻三套电路，`trial=0` 只预热。三臂的峰值内存是整个进程高水位，不能分摊到各臂。保存全部成功试验及其公开输入摘要，断点按完整形状恢复。重新启动时未完成的记录另存，禁止拼接不同 Setup。独立计时与主网格分开统计。
- `wide.py` 将数值训练和证明分进程串行执行，模型退出后才启动证明进程。峰值 RSS 分别记录训练子进程与所有子进程最大值，不能将后者解释为仅证明阶段的内存。重放时从受信任的归档版本固定验证密钥，公开验证不需要私有见证。
