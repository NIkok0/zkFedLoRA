# 持久化轮次存储与并发提交

该版本为 Linux 单机多进程提供本地轮次存储。根目录包含固定验证密钥、锁文件、状态文件和轮次快照。状态文件记录递增版本、首轮计划、当前授权计划和已发布快照索引。其他进程可以从磁盘重新加载状态继续运行。

## 提交过程

1. 读取一个完整状态版本，并检查请求轮次仍是当前授权轮次。把授权客户端的公开 statement.bin、adapter.json 和 decoder.bin 复制到本地快照，再用该快照做准入验证和聚合。私有 witness 和数据打开留在客户端。
2. 写入并同步计划、公开提交、结果和目录。快照目录在验证过程中只由发起进程使用，独立读者按状态文件中的索引访问已发布轮次。
3. 获取排他文件锁，核对状态版本、授权轮次、计划摘要和固定密钥摘要。通过后写入新的状态临时文件并同步，再原子替换状态文件，发布快照索引并清空活动轮次。并发提交只会有一个版本比较成功。参考 [flock(2)](https://man7.org/linux/man-pages/man2/flock.2.html)、[rename(2)](https://man7.org/linux/man-pages/man2/rename.2.html) 和 [fsync(2)](https://man7.org/linux/man-pages/man2/fsync.2.html)。
4. 用可信调度打开下一轮，读出持久化的头快照，从其已记录的聚合 adapter 和状态摘要派生下一轮计划。打开下一轮同样持有文件锁。

低于阈值或丢失版本竞争的执行不会改变已发布状态。进程在发布前退出可能留下未索引目录，读取和审计会忽略这些目录。若状态替换后目录同步报错，调用方可重新读状态确认可见结果；实现保留已被状态引用的快照。存储目录应由可信本地进程管理，底层文件系统需支持使用的锁、重命名和同步语义。

## 命令

| 命令 | 用途 |
| --- | --- |
| `init-decoder-store VK GENESIS_PLAN STORE` | 固定验证密钥，将可信首轮计划设为活动计划 |
| `decoder-store-status STORE` | 查看状态版本、活动计划、已发布快照与各轮摘要 |
| `decoder-store-plan STORE` | 导出当前活动计划 |
| `finalize-decoder-store-round STORE ROUND SUBMISSIONS` | 在指定轮次冻结提交、验证、聚合和发布 |
| `open-decoder-store-round STORE SCHEDULE` | 从已发布头部派生并打开下一轮 |
| `audit-decoder-store VK GENESIS_PLAN CHAIN_SCHEDULE STORE` | 用外部可信输入重新验证全部预期轮次与聚合结果 |

审计端持有自己的可信验证密钥、首轮计划及调度清单。它从状态文件定位快照，检验快照结果摘要，再验证实际 proof 和 adapter，重算各轮聚合和父状态绑定。原始上传目录的后续修改不影响已经冻结的提交。

## 复现

在项目根目录运行，复用 decoder 验证密钥：

~~~sh
demo="$(mktemp -d)"
(cd proof && go build -buildvcs=false -mod=readonly -o "$demo/zkfed-proof" .)
"$demo/zkfed-proof" setup-decoder "$demo/keys"
python3 -m zkfedlora.decoder_store_smoke "$demo/zkfed-proof" "$demo/keys"
~~~

验收脚本生成两轮四份真实客户端 proof，覆盖低于阈值、并发结算、并发打开、重开进程后继续上一轮状态、拒绝请求旧轮、修改上传源目录、忽略未索引目录和拒绝损坏结果。审计端使用单独目录中的公开快照。当前为单机文件存储，跨机器一致性、网络服务与自动清理未索引快照属于后续工作。

