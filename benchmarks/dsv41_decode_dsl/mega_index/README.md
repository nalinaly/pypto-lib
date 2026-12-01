# C1A 完整索引与候选重选的 A5 对照

A 调用 PyPTO-lib 的 C1A 模型函数，以 Simpler HBG 调度。B 调用 CANNBotDSL 样例的准备入口并重放 NPU 图。两者使用同一批逻辑输入、权重、候选和历史缓存。下表中的层号从 0 开始。

| 边界 | A | B | 规格与外部读写 |
|---|---|---|---|
| L20 完整索引 | `project_index_key`、`publish_index_rows`、`c1a_index`、`select_qli`，包含 score metadata | `mega_full_index`，分离的 K/scale，`storage_mode=0` | B4、S6、24 个 token。读本层激活、量化 QR、压缩 latent 与历史 Index K。发布新 K/scale、每行 512 个 token 和 2048 个候选块及数量 |
| L24/28/32/36 候选重选 | `qkv_quant`、WQA、`q_norm_quant`、`c1a_index`、`score_reindex` | `mega_reindex` 长上下文 `PA_BBND` | B48、S6、288 个 token。读本层激活、L20 的 K 缓存和逐行 2048 个候选块，输出每行 Top512 |

L20 的公开入口支持 B1/2/3/4 和 S6/8/16。采用共同支持的 B4，每个请求保留 262144 行历史。两个用例都额外分配 S=6 的当前行，页长 128，页表容量为每请求 262272 行，六个 query 分别可见 262145 至 262150 行。每个请求有独立的物理页。Reindex 的长 PA 可对 256K 历史寻址，每行从候选池读取至多 16384 个位置。

完整索引从量化 QR 开始。PyPTO 输入为有物理 padding 的 FP8 QR 与 MX_A_ZZ scale，DSL 输入提供 24 个逻辑 QR 行。Reindex 从 BF16 激活开始，双方的设备时间都计入 WQA、归一化和量化 QR 的开销。完整模型会将本层 QR 与主注意力共享，在该整层中分摊 QR 成本需要单独测量。Compressor、注意力主 Q 投影、attention、模型其他层均位于本对照边界之外。生产调用见 [C1A full](../../../models/deepseek_v4_1_flash/decode_c1a_full.py) 与 [C1A reindex](../../../models/deepseek_v4_1_flash/decode_c1a_reindex.py)。

## 输入与数值验证

每个请求用独立固定种子打乱历史块，从中取 2047 个。每块 8 行，512 个块的首行使用最高分数级，其余 1535 个块的首行使用次高分数级。其余历史位置使用最低分数级。以正值投影和单位 RoPE 控制 cutoff 处的分数间隔，每行 Top512 集合与“2047 个历史块 + 最新可见块”的候选集合均唯一。完整索引的 K 经 RMSNorm 后为 1，E2M1 单行应为 64 个 `0x66`，E8M0 应为四个 `125`。

- PyPTO Top512 是物理行，按每请求页表转为逻辑位置，再与 CPU 预期逐行核对。候选为逻辑块号。DSL 允许候选以任意顺序发布，因此独立核对排序后的集合、计数和 token；同时记录原始候选行已有序的数量。
- L20 分别检查完整 K 和 scale 缓冲，包括所有未修改字节。每次计时前只还原本步新写的 6 行。reindex 使用同一规则构造 L20 候选池，读取缓存，其输入池逐行含不同请求对应的候选。每个分段先校验一次，并在最后一次实测后再校验。
- 本输入主要验证索引集合、候选池、缓存发布和设备时间。权重采用可解析的常量，RoPE 为单位旋转，未覆盖量化边界、位置旋转与真实权重分布。

## 复现

按[上级说明](../README.md)准备两个解释器与 CANN 环境。下列命令中的 `RUN` 是新建的独立 scratch，`DSL` 指向样例仓。两个环境脚本分别加载各自工具链，均可用 `PYPTO_PYTHON`、`DSL_PYTHON` 显式指定解释器。DSL 运行环境需带有 `patch` 命令。

```bash
export RUN=/path/to/index-bench-run
export DSL=/path/to/cannbot-dsl
export PYPTO_ENV=/path/to/pypto-env.sh
export DSL_ENV=/path/to/dsl-env.sh
export TASKQUEUE_DEVICE_CONF=/path/to/fwic/performance-task-submit.conf
bash run.sh compile full
bash run.sh compile reindex
bash run.sh submit full
bash run.sh submit reindex
python3 record.py --full-job "$RUN/jobs/<full-job>" --reindex-job "$RUN/jobs/<reindex-job>"
```

每项自动分配单张 A5 卡。脚本在作业内读取 `TASK_DEVICE`，按 A1、B1、B2、A2 顺序依次计时，每段 5 次。A 取 Simpler STRACE 的 `aicore_wall`，剔除预热；B 从 profiler 的 `MODEL_EXECUTE` 找首个业务核开始至末核结束，每条融合图只有一个业务核。图捕获、主机调用、启动前数据恢复及校验均在设备计时间隔外。离线运行 `python3 record.py` 可由原始分段数据重新生成下表。

样例版本为 `cann/cannbot-dsl@e2f51ef`，DSL 包为 0.8.4。样例在该版本直接编译时，两个用例都会遇到 `vstore_unalign_begin` 缺失。作业内复制样例并应用本目录的两份补丁，将向量压紧写按 0.8.4 的“在目标缓冲开游标、按原掩码写入、关闭游标”三个调用表达，保留原位置、掩码、循环及算法。A 模型基线为 `hw-native-sys/pypto-lib@953a3d6f`。

## 实测结果

| 用例 | 实际卡号 | A1 µs | B1 µs | B2 µs | A2 µs | PyPTO µs | DSL µs | DSL / PyPTO − 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 2 | 113.550 | 430.799 | 422.326 | 112.809 | 113.180 | 426.562 | +276.89% |
| reindex | 7 | 361.900 | 656.871 | 652.393 | 362.163 | 362.032 | 654.632 | +80.82% |

两项四段均通过 CPU 数值校验，每段剔除预热后各有 5 个设备读数。完整索引双方均在 24/24 行得到相同 Top512、候选集合和候选数，完整 K/scale 各 0 字节差异。DSL 的候选原始顺序有 0/24 行升序，PyPTO 有 24/24 行升序。Reindex 双方的 288/288 个 Top512 集合完全一致。该数据使用上文的固定分数分布，不能用来推算整层速度。L20 和 reindex 分属不同 B，性能变化应在各自同一行内比较。两组卡号、作业号、逐次读数和每段校验均保存在 [records.json](records.json)。
