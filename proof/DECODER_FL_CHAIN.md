# 两轮联邦 LoRA 训练的状态衔接

多轮验证从一个已授权的首轮计划出发。每轮按 [单轮准入与聚合](DECODER_FL_ROUND.md) 验证客户端 proof 与 adapter，再复算定点 FedAvg。只有通过复算的结果可以作为下一轮训练起点。

## 下一轮计划

给定上一轮的计划、公开提交快照和聚合记录，服务端使用 plan-next-decoder-round 重新检查 proof 和聚合结果。该命令读取可信的下一轮调度，要求轮次正好递增 1，并生成新的 plan：

| 计划字段 | 来源 |
| --- | --- |
| run_id、frozen_base | 上一轮已授权计划 |
| round | 可信调度，必须等于上一轮 + 1 |
| parent_state | 上一轮复算通过的 state_digest |
| initial_adapter | 上一轮复算通过的 adapter_digest |
| min_accepted、clients、每客户端数据根与 slot | 可信的下一轮调度 |

客户端可以从上一轮经过验证的记录取得聚合 A、B，作为下一轮本地训练的确切起点。新一轮仍由单轮验证接口核对本轮标识、父状态、初始 adapter 和最终 adapter。用于重新证明的 demo fixture 读取同一份客户端登记打开；每轮的训练上下文、statement 和 proof 分别产生。

## 独立审计

verify-decoder-chain 接收可信 decoder 验证密钥、首轮计划、后续轮次调度清单，以及公开链目录。每个 round-N 目录有 plan.json、submissions/ 和 result.json。审计器验证每一轮的 plan 是否等于由先前已验证结果派生的 plan，再核对 proof、接纳集合、定点聚合与状态承诺。清单要求的最后一轮结果缺失时，审计失败。

下一轮调度文件格式示例：

~~~json
{
  "version": "zkfedlora/decoder-schedule/v1",
  "round": 2,
  "min_accepted": 2,
  "clients": [
    {"client_id": 7, "dataset_root": "<32-byte lowercase hex>", "slot": 0},
    {"client_id": 9, "dataset_root": "<32-byte lowercase hex>", "slot": 1}
  ]
}
~~~

链调度文件使用 "zkfedlora/decoder-chain/v1" 版本，rounds 数组按顺序包含后续各轮的上述对象。这里的目录审计验证调用方指定的首轮与后续计划序列。[持久化轮次存储](DECODER_STORE.md) 负责单机并发提交和快照发布。

## 复现

从项目根目录运行，可复用 [decoder](DECODER_TRAINING.md) 证明密钥。

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.decoder_chain_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

两位客户端各生成两份真实 decoder proof。独立审计进程验证完整两轮，只读取公开 artifacts。负例覆盖：替换第二轮父状态与起始 adapter、删去最后一轮结果、用伪造上一轮结果申请新计划、提交绑定到错误初始 adapter 的语句，以及同一客户端重放上一轮的有效 proof。

服务端和审计端的独立入口：

~~~sh
zkfed-proof plan-next-decoder-round VK PREV_PLAN PREV_SUBMISSIONS PREV_RESULT SCHEDULE NEXT_PLAN
zkfed-proof verify-decoder-chain VK GENESIS_PLAN CHAIN_SCHEDULE CHAIN_DIR
~~~

