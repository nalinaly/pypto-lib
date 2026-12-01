# DSV4.1 的 12 个 CANNBotDSL 算子与 PyPTO-lib 对照

2026-12-01 在 Ascend 950 上完成 13 组单卡对照，共 260 个正式设备读数。覆盖 recipes 指引列出的 8 个算子，另测样例仓中的 mega_mla、mega_compressor、mega_full_index 和 mega_reindex。SWA 和双路 attention 分别测量同一个 mixed_quant_sparse_flash_mla。A 为 PyPTO-lib `953a3d6f` 的模型子图，由 Simpler HBG 调度。B 为 CANNBotDSL 0.8.4 运行 `cannbot-dsl@e2f51ef` 的样例。[recipes 算子清单](https://gitcode.com/cann/cann-recipes-infer/blob/42eb92c882d3fe87e0af542aefeffa648906ff41/docs/models/deepseek_v4_1/deepseek_v4.1_cannbotdsl_operator_guide.md) · [样例仓](https://gitcode.com/cann/cannbot-dsl/tree/e2f51ef/samples/attention)

每请求 1 个验证 token 加 5 个草稿 token，T=6B。有历史 KV 的用例按每请求 262,144 个历史位置设置。每行独立自动分配一张卡，固定设备运行 A×5、B×5、B×5、A×5，预热剔除。表内为 µs，变化按两侧各 10 次未舍入读数的均值计算。A 取 Simpler AICore wall，含设备调度；B 取 ACLGraph 中首个业务核启动至最后一个业务核结束的跨度，含核间间隔。主机启动、固定输入的预处理和 DSL 图外 metadata 均在表外。不同算子有重叠的业务边界，未计算整层加速比。

| 算子或实测子图 | B | 卡 | A1 | B1 | B2 | A2 | PyPTO | DSL | DSL 耗时变化 | 校验边界 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mixed_quant_sparse_flash_mla · SWA | 48 | 5 | 33.04 | 25.53 | 25.39 | 33.22 | 33.13 | 25.46 | -23.16% | attention 输出通过 |
| mixed_quant_sparse_flash_mla · 双路 | 48 | 5 | 88.52 | 67.98 | 68.02 | 87.75 | 88.13 | 68.00 | -22.84% | attention 输出通过 |
| attn_epilogue + HC post | 48 | 5 | 147.56 | 208.69 | 210.04 | 146.24 | 146.90 | 209.36 | +42.52% | 更新后的 residual 通过 |
| mega_compressor + 缓存发布 | 32 | 5 | 49.92 | 18.06 | 18.03 | 50.19 | 50.05 | 18.04 | -63.95% | A 的缓存差 1 字节 |
| mega_mla | 1 | 6 | 55.75 | 54.12 | 54.60 | 55.01 | 55.38 | 54.36 | -1.84% | 单位方差历史 KV 通过 |
| engram_gate | 48 | 5 | 44.38 | 11.65 | 11.66 | 44.34 | 44.36 | 11.66 | -73.73% | 残差门输出通过 |
| indexer_prologue_qw | 48 | 4 | 29.12 | 19.16 | 18.74 | 29.09 | 29.11 | 18.95 | -34.89% | Q、scale、权重通过 |
| indexer_prologue_k | 48 | 3 | 31.64 | 23.24 | 23.28 | 31.69 | 31.67 | 23.26 | -26.55% | 诊断：FP4 半值舍入不同 |
| attn_prologue | 48 | 5 | 85.72 | 76.26 | 75.92 | 88.97 | 87.34 | 76.09 | -12.88% | 诊断：Q 和 KV 超共同阈值 |
| quant_lightning_indexer | 48 | 4 | 910.51 | 1117.02 | 1116.19 | 910.84 | 910.67 | 1116.61 | +22.61% | Top512、候选集合通过 |
| quant_sparse_lightning_indexer | 48 | 5 | 472.19 | 357.81 | 357.29 | 471.68 | 471.94 | 357.55 | -24.24% | 候选重选 Top512 通过 |
| mega_full_index | 4 | 2 | 113.55 | 430.80 | 422.33 | 112.81 | 113.18 | 426.56 | +276.89% | 候选集合、计数、K 缓存通过 |
| mega_reindex | 48 | 7 | 361.90 | 656.87 | 652.39 | 362.16 | 362.03 | 654.63 | +80.82% | Top512 通过 |

## 哪些数字可用于选型

- **输出投影和 Compressor** 都比较完整的下游输出。输出投影接上 HC post 后，DSL 慢 42.52%；Compressor 接上缓存发布后，DSL 快 63.95%。Compressor 双方的 latent、state 均通过。DSL 发布字节与参考完全一致，PyPTO 发布 30,720 字节中有 1 字节不同。从 PyPTO 的设备 latent 重新量化可逐字节复现该差异。[子图和缓存校验](RESULTS.md)
- **mega_mla** 在 B=1、H=64、256K 下，双方均完成从 hidden 到 attention 输出、窗口写回的完整路径。用模型量化的单位方差 BF16 历史激活时，4 段校验均通过，DSL 约快 1 µs。直接随机生成编码和 scale 的另一份输入在相同规格出现 Q 舍入差异；B=48 的原测试两次返回 507014。小批量结果仅适用于其输入分布和规格。[小批量结果和精度诊断](RESULTS.md#同一-mega_mla-规格的精度边界)
- **Engram 门控和 Indexer QW** 的输出均通过共同参考。Engram 读写 residual 时，PyPTO 使用 FP32 容器并将结果舍入 BF16，DSL 使用 BF16 容器。QW 的 Q 和 scale 逐字节相等。适配时需保留相应的 residual 类型与 head weight 缩放。[Engram 校验](records/engram/segments.json) · [QW 校验](prologues/README.md)
- **Indexer K 前处理和 Attention 前处理** 各自实现的 CPU 参考均通过，但两者不能直接按共同精度契约替换。Indexer K 有 186 / 18,432 个缓存字节受 E2M1 半值舍入影响。Attention 前处理有 811,300 / 9,437,184 个 Q 元素超共同阈值，窗口 KV 也有 668 个 payload 元素与 18 个 scale 超差。这两行仅提供诊断耗时。[前处理复现和独立参考](prologues/README.md)
- **QLI、QSLI 和两个融合索引子图** 校验每行所选位置的集合与范围。PyPTO 的 Top512 使用物理位置，DSL 返回请求内逻辑位置。QLI 和 mega_full_index 的候选集合均通过，DSL 原始输出的块号未全局升序。需要物理地址或有序块号的下游，还要计入地址转换或重排。融合 L20 使用原生支持的 B=4，除 Top512 外还校验了候选数和整个 K 缓存。索引数据有固定候选与分数分布。[QLI/QSLI 的地址与计时边界](index_selection/README.md) · [两个融合索引子图](mega_index/README.md)

## 复算与复测

在 `benchmarks/dsv41_decode_dsl` 下运行 `python3 all_results.py`，可由仓库内的逐次读数复算整张表，只需 Python 标准库。原始分段记录保留实际卡号、任务号和精度计数；所有上板脚本均经队列自动分配设备。按子目录说明可重新生成输入、编译并上板。[环境与主基准](README.md) · [三个前处理](prologues/README.md) · [两个索引单算子](index_selection/README.md) · [两个融合索引子图](mega_index/README.md)
