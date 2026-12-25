# P3.3.5 Width × Rank × Clients

固定 64/128/256 × 2/4/8 × 2/4/8/16，配对比较 BN254 Groth16 Dense 和共享 Gram。两项绝对误差上限保持 1/500。结构扫描使用现有 TestJointScale 的 scaleSample 合成等权 Q16 因子和 low8 度量，逐臂编译、执行 R1CS Solve。主端点为同一配置同一批次两臂正式生成耗时中位数之比，单列验证时间。排除预热，禁止将 Solve、约束数或 FFT 域作为实际证明耗时。按客户端数升序报告实测变号区间，±5% 作为敏感性带。不同形状的绝对计时可能受机器批次影响。

复用历史双误差联合证明的同形状配对记录，P334 采用同架构字节模型，其他历史数据采用合成测试。以已有的 64/8 同域分歧为起点，优先实测 16 客户端，并加入 9、10、11 等网格外历史邻点。后续按资源分批追加。每种形状每个后端保存独立断点，大形状分开进程以控制内存。结构边界只用于筛选待测位置。无论文改动。

从仓库根目录运行（Go 环境与 proof/go.mod 一致，Python 3）。确保未设置其他 SCALE_* 测试开关。

```sh
D=experiments/utility/boundary
python3 "$D/run.py" /tmp/grid335 build
python3 "$D/resume.py" /tmp/grid335
python3 "$D/report.py"
```

resume 先补全扫描，再对 64/8 的 10、11 客户端做同机交叉复测，随后补齐没有历史或新增配对计时的主网格。合计约束不超过 320 万时交替顺序，较大形状逐臂独立运行以降低内存峰值（separate，不控制顺序效应）。可通过 resume 第二个参数调整切分点。大域需要充足内存，Go 软限制不保证可运行。paired 每组全部通过后原子移动 CSV，分臂模式每臂通过后写入 JSON。重启时跳过已完成单元，正在运行的单元重做。请勿并发运行。只保留计时和验证通过的记录，未归档证明二进制。

单独执行示例

```sh
python3 "$D/run.py" /tmp/grid335 scan
python3 "$D/run.py" /tmp/grid335 paired 64,8,10 64,8,11
python3 "$D/run.py" /tmp/grid335 prove 128,8,16
```
