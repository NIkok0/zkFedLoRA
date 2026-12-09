# 一轮可验证的 decoder FedAvg

服务端接收公开训练语句、decoder 联合 proof 和 Q16 adapter。先按可信轮次计划做准入，再对所有验收通过的 adapter 分别平均 A、B，输出下一轮 adapter 与状态承诺。审计端用同一公开提交目录、可信计划和 decoder 验证密钥独立复算。

## 轮次计划与准入

- 服务端通过可信渠道固定 run、轮次、父状态、训练配置、冻结基座摘要、起始 adapter 摘要与最低验收人数。每个客户端只注册一次，并指定其登记根和本轮 slot。当前每个客户端提交一步本地 SGD，步骤编号为 0。
- 客户端向服务器交付的目录为 `client-<id>`，包含 `statement.bin`、`decoder.bin`、`adapter.json`。其中 adapter 是公开的有符号 Q16 A/B 因子。私有训练见证及 Merkle 打开只传给本地 prover。
- 验收先检查计划，随后解码并计算 artifact 的规范摘要，最后验证 decoder 联合 proof。聚合直接使用这份已经解码并校验的 adapter。每个结果中的接受条目记录训练语句、proof 和 adapter 的摘要。
- 无授权的提交目录不参与本轮。达到最低验收人数时写入结果文件；未达阈值时命令失败，结果文件不创建。

## 定点聚合与可复算状态

对通过验证的 k 个 adapter，在 A 和 B 的每个对应位置独立取等权平均。编码值的舍入规则为 $\lfloor \sum_i a_i/k+1/2\rfloor$，负数平局也向正方向。先做整数求和，再进行一次除法舍入。此规则是在同样大小的本地 batch 上对 LoRA 因子做 [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html)，与对稠密更新做平均是两个不同的策略，后者的精确低秩堆叠可参阅 [FLoRA](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28312c9491d60ed0c77f7fff4ad86dd1-Abstract-Conference.html)。

训练计划按客户端 ID 排序后编码。状态承诺绑定计划摘要、排序后的接受条目和聚合 adapter 摘要。计划摘要同时绑定父状态、轮次编号与客户端各自的登记根。独立验证会重新执行准入和定点平均，核对完整的结果记录。轮次结束后，可以将输出状态摘要和 adapter 摘要用于构造下一轮计划。

本版的服务端和审计端都需要取得公开 adapter 与 proof。一个可信轮次计划和一致的公开提交快照是复算条件。协议输出可复算记录，计划授权、提交快照发布和跨进程并发的轮次状态管理由调用方提供。

如何把该轮输出变成下一轮输入见 [跨轮状态衔接](DECODER_FL_CHAIN.md)。

## 复现

从项目根目录运行。可以复用 [decoder 端到端证明](DECODER_TRAINING.md) 的 Groth16 参数。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.decoder_round_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

两位客户端实际生成 proof，第三个客户端目录放入第一位客户端的完整提交作为重放负例。脚本检查服务端仅聚合合法更新，独立审计端验过同一个状态摘要。其余测试覆盖调整计划中的客户端顺序、篡改聚合值、替换提交的 adapter、修改 proof、错轮次与重复授权。

手动运行时，从同一个根目录和已有的 `demo` 继续。只有两位客户端提交，第三位客户端会作为缺失提交记录。

~~~sh
"$demo/zkfed-proof" decoder-round-fixture "$demo/fixture"
for id in 7 9; do
  client="$demo/fixture/clients/client-$id"
  submission="$demo/submissions/client-$id"
  mkdir -p "$submission"
  "$demo/zkfed-proof" prove-decoder "$demo/keys" "$client/statement.bin" \
    "$client/witness.json" "$client/membership.json" "$submission/decoder.bin"
  cp "$client/statement.bin" "$client/adapter.json" "$submission/"
done
"$demo/zkfed-proof" aggregate-decoder-round "$demo/keys/vk.bin" \
  "$demo/fixture/round.json" "$demo/submissions" "$demo/result.json"
"$demo/zkfed-proof" verify-decoder-round "$demo/keys/vk.bin" \
  "$demo/fixture/round.json" "$demo/submissions" "$demo/result.json"
~~~

