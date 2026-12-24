# P3.3.3 真实聚合证明闭环

沿用 [P3.3.2](../../results/utility/ablation/README.md) 的初始化、训练窗口和指标。12 条四轮轨迹均需通过，两层都验真后才安装更新。所有实际秩取自重算的 Q16 候选。容量 9，4 客户端共享 Gram，11 客户端 Dense。上限均为 0.002。每个种子从独立的初始适配器开始。

## 从公开材料复验

从仓库根目录运行下列命令。需要 Go 及 proof/go.mod 依赖。公开复验只需 Python 标准库，不需要模型、私有因子、盐、证明密钥或重新 Setup。先选定可信提交，核对其中的验证密钥文件和链末摘要。验证密钥不可由外部提交者任意替换。

```bash
set -e
D=experiments/utility/verified
B=$(mktemp -d)
export GOMAXPROCS=4
python "$D/build.py" "$B/worker"
python "$D/loop.py" "$B/worker"
python "$D/report.py"
```

无模型参数时，缺任意一轮即失败。验证器重建每份公开授权，检查前序证明链接、种子、层、轮次、活跃秩、客户端顺序、等权、阈值、P3.3.2 原记录摘要与密钥指纹，反序列化证明并调用 Groth16 Verify。每份再执行错误状态和错误校准承诺反例。一个长期驻留的独立验证进程负责复验。它与证明进程共用同一套 gnark 实现。JSON 校验和只用于断点完整性检查。

## 训练重放与断点

依赖 P3.3.2 的运行环境和本地模型。T 指向包含 tiny-stories-1m 的资源根目录。保留记录运行会重新训练、检查候选并复验证明，只有缺失的轮次会发起新的证明。全新测量请在独立副本中使用空的 experiments/results/utility/verified 目录。不要将私有因子、盐、训练文本或证明密钥写入结果。请勿启用 python -O。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u "$D/loop.py" "$B/worker" "$T"
```

单写入者，按完整轮次原子替换。中断后已有轮次会用对应的历史验证密钥复验，未完成轮次可生成新密钥，指纹各自进入状态。证明耗时仅含 Prove，验证耗时仅含首次正确 Verify。复验、负例、序列化和训练不计入这两个数。

## 边界

电路约束的是经过承诺的容量因子、授权语句和校准度量下的两项残差。客户端本地训练、候选选择、实际秩与补零一致性、度量估计、密钥来源和状态链接策略由实验宿主处理。公开验真不能单独证明训练来源或最小秩。这里采用本地实验 Setup 和模拟授权，不提供多方可信设置。每轮的公开材料保存证明、公开校准承诺、客户端及候选因子摘要、语句元数据、验证密钥指纹与计时。

运行 `python "$D/negative.py" "$B/worker"` 可逐份检查正确输入、错误验证密钥和同轮另一层的候选摘要。脚本要求正确输入通过，反例由 gnark 明确拒绝，识别本次依赖返回的两种验证错误。
