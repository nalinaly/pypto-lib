# C1A 索引选择的 A5 对照

QLI 对整段历史打分，输出 512 个 token 和 2048 个候选块。QSLI 只对这 2048 个候选块中的可见 token 重新打分，输出 512 个 token。一个候选块包含 8 个相邻逻辑位置。A 使用模型的 `decode_indexer.select_qli` 或 `score_reindex`，B 使用公开的 `quant_lightning_indexer` 或 `quant_sparse_lightning_indexer`。

## 输入和校验

- B=48，每请求独立的 262144 个历史 token，步长 6（Dspark=5），共 288 个查询。每一行只看见同一请求中到当前 token 为止的历史。PA 页大小 128，页表使用固定种子打乱。每个请求保留 2049 页。
- Q 和 K 是 MXFP4 E2M1，实数头维 128，每 32 元素一个 E8M0 scale。Q 有 32 个头，K 只有一个头。PyPTO 内部将原始 BF16 头权重乘以 1/64；DSL 收到同样缩放后的 FP32 权重。QSLI 的 DSL 输入把每 8 行 K 的 512 字节与 32 字节 scale 打包，两端上板前完成布局转换。
- CPU 使用 8192 个随机键构成字典，每个缓存行随机选取一项。设备侧完整物化每个请求、每页的数据。CPU 对每行的全部可见位置独立打分，按 BF16 逐头累加。该输入覆盖量化打分、随机页表、不同长度和并列分数。耗时与候选分布有关。
- Top512 检查位置范围、唯一性和第 512 大分数。所有严格高于边界的元素必须入选，边界同分可以互换。QSLI 两端使用相同的、CPU 生成的 QLI 候选。QLI 还检查候选数量、块内最大值 Top2048 及最新的不完整块。
- PyPTO Top512 是物理地址，DSL 返回请求内逻辑位置。CPU 使用逆页表将 PyPTO 输出转回逻辑位置，并检查所属请求。PyPTO 导出的 QLI 候选按逻辑块号升序，DSL 交付相同选择规则的集合，行内排列可不同。需要升序候选或物理地址的调用方应另行计入重排或地址转换成本。

## 重跑

环境变量 `PYPTO_ENV`、`DSL_ENV`、`PYPTO_PYTHON`、`DSL_PYTHON`、`DSL` 和 `TASKQUEUE_DEVICE_CONF` 的含义见 [上一级说明](../README.md)。两个环境脚本应各自加载 CANN。准备、提交与生成结果分别由 `run.sh`、队列和 `collect.py` 完成。

```bash
export INDEX_RUN=/path/to/empty/index-selection
bash run.sh prepare
bash run.sh submit qli
bash run.sh submit qsli
```

每次提交自动分配单卡，在同一设备上先后执行 A5、B5、B5、A5。表中的 A 时间取 HBG 的 `aicore_wall`，B 时间取独立图重放中唯一的业务 MIX 核。预热、输入布局转换和主机端输出校验均在计时外。QLI 的 A 子图含单核 `qli_score_metadata`，DSL 接口的可复用 AICPU metadata 在图重放前准备。QSLI A 子图包含候选路由与作业准备。此差异属于当前生产入口的边界。

测试使用 PyPTO-lib `953a3d6f`、PyPTO `91a15d49`、cannbot-dsl 样例 `e2f51efb` 与 CANNBotDSL wheel 0.8.4。`compat.py` 将样例中的向量压缩写接口换成 0.8.4 的等价调用，并在本次任务目录生成可审阅的 diff。

## 实测设备时间

单位为 µs，每段五次。变化率用两端各十次读数的均值计算。

| 算子 | 自动分配卡 | A1 | B1 | B2 | A2 | PyPTO | DSL | DSL 耗时变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QLI 整段打分与候选选择 | 4 | 910.51 | 1117.02 | 1116.19 | 910.84 | 910.67 | 1116.61 | +22.61% |
| QSLI 候选重打分 | 5 | 472.19 | 357.81 | 357.29 | 471.68 | 471.94 | 357.55 | −24.24% |

四段各自校验全部 288 行。两组 QLI 的 Top512 与候选集合均通过分数边界检查。A 端每段有 288 行候选全局升序，B 端每段有 0 行。QLI profiler 还记录了不属于图内业务核的 `InplaceFillScalar` 事件，采用图内 MIX 核设备时间的上表未计入这些事件。[QLI 全部读数](qli-results.json) · [QSLI 全部读数](qsli-results.json)
