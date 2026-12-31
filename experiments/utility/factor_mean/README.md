# 因子平均对照

使用 [P3.3.2](../ablation/README.md) 的同一批客户端更新，检查单独平均两个因子得到的适配器满足双误差上限的频率。对应[论文 §2–3](../../../paper/zkFedLoRA.md#2-background-and-related-work)。[本次重放](../../results/utility/factor_mean/summary.csv)已完成全部 48 轮。因子平均双通过 0 轮，28 轮仅激活超限，20 轮两项超限。[逐投影](../../results/utility/factor_mean/layers.csv)中仅一个输出投影通过，两项判定均未因最终舍入而翻转。数值结果只对应本批输入和权重，不代表其他聚合规则。

**论文表注**　因子平均只对照 [FLAGuard](https://doi.org/10.1109/TMC.2025.3641570) 图 2 与算法 3 中先分别聚合因子、再相乘的顺序。这里按 P3.3.2 取等权，因子均值舍入到 Q16。FLAGuard §V 采用样本数加权。该对照不涉及掩蔽、IGSCC、哈希交换或协议计时。

## 串行运行

在仓库根目录运行。检查与汇总只需 Python 和 NumPy。重放还需要原始 TinyStories 资源和[原训练环境](../../results/utility/ablation/README.md)，包括 PyTorch 和 Transformers。使用独立输出目录。已有其他实验时，等它们结束后再重放。

```bash
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
D=experiments/utility/factor_mean
python3 "$D/baseline.py" check
python3 "$D/test_factor_mean.py" -v
```

`check` 只校验历史记录与窗口清单。将 `T` 设为含 `tiny-stories-1m/` 的目录。原始因子只能用模型和训练文本重算。禁用 Python 优化模式，以保留断言。

```bash
OUT=experiments/results/utility/factor_mean
python3 -u "$D/baseline.py" run --root "$T" --out "$OUT"
# 已有完整断点时，可单独重建五份 CSV
python3 "$D/baseline.py" report --out "$OUT"
```

每轮原子保存。中断后沿用相同目录和环境重跑 `run`。已完成种子核对摘要后跳过，部分完成的种子从第一轮重建内存状态并逐轮比对旧记录。保存整个输出目录，包括版本标记 `.factor-mean` 和 12 个 `factor-*.json`。同一目录使用文件锁。运行期间不写回已有消融、证明或边界实验记录。

## 对照口径

- 按种子 33201–33212、每种子 4 轮、每轮 4/11/4/11 客户端重放。核对窗口、客户端因子、校准度量、原四条选择规则及精确参照 NLL。只有原自适应结果进入下一轮。摘要或原决策不符时停止。
- 对每个投影直接复用 [factor_average](../../../zkfedlora/aggregation/tinystories_aggregation_loop.py)。整数均值取最近值，恰好一半向正无穷方向舍入。保留本轮客户端的实际因子宽度。种子 33209 第一轮 `v_proj` 的自适应输出为 9，第二轮该投影做因子平均的输入与输出均为 9。表中秩指因子宽度。
- 设客户端 Q16 整数矩阵乘积的和为 $S$。舍入前取 $[(\sum_i B_i)(\sum_i A_i)-nS]/(n^2\,2^{32})$，舍入后取 $[n B A-S]/(n\,2^{32})$，这里 $B,A$ 是舍入后的整数因子。用[原整数判定](../ablation/numerics.py)对同一个 Q24/Q48 度量逐项检查，两项上限各 **1/500**。两投影均达标才通过。所有候选都计算留出集 KL（精确参照到候选）和绝对 NLL 差。
- 仅比较同轮效应。原四组沿用归档值，新增一组因子平均。没有新增证明，不改变原有四项统计检验，不保存模型、文本或客户端原始因子。

## 完整输出

| 文件 | 行数 | 含义 |
|---|---:|---|
| `layers.csv` | 480 | 48 轮 × 5 种方法 × 2 个投影。`pre_*` 仅用于因子均值舍入前的诊断 |
| `rounds.csv` | 240 | 两投影各项最大误差、是否超限、KL、NLL 差 |
| `seeds.csv` | 60 | 各种子内四轮平均效用和互斥的通过、仅参数超限、仅激活超限、两项超限计数 |
| `paired.csv` | 48 | 同种子因子平均减各对照。通过轮数差越大表示通过越多，效用差越小表示越接近参照 |
| `summary.csv` | 5 | 全部种子等权汇总。两项超限可以发生在不同投影 |

仅在 48 轮齐全后生成汇总。测试用的临时数据随测试结束删除。
