# DSV4.1 decode 子图在 A5 上的 PyPTO 与 CANNBotDSL 对照

全部 12 个算子、13 个用例的设备耗时与精度边界见[全量对照表](ALL_OPERATORS.md)。

第一轮比较三个融合子图和两个单任务对照。A 运行 PyPTO-lib 的生产子图，由 Simpler HBG 调度。B 运行 CANNBotDSL 样例，两个需要补齐输出的融合子图另接一个 DSL 核。汇总表、校验结论及两次超时记录见[实测结果](RESULTS.md)。

| 用例参数 | 输入规模 | 两侧校验的边界 |
|---|---|---|
| `epi` | B=48，T=288，NG=8 | 从 attention 输出、residual 与 mix 到 HC post 的 FP32 residual |
| `reuse` | B=48，T=288，窗口 128，压缩 Top-512 | 从归一化 hidden 和已有索引到 attention 输出及写后的窗口 cache |
| `cmp` | B=32，T=192，压缩比 2，state 容量 8 | 双投影、池化、归一化与发布产生的 latent、state 和 FP4 cache 行 |
| `dual` | B=48，T=288，窗口 128，加 512 个压缩位置 | 固定 Q、写后 KV 和 sink，校验双路 attention 输出 |
| `engram` | B=48，T=288，4 路，每路 5120 维 | 相同 BF16 可表示的 residual、K、V 和 FP32 权重，到更新后的 residual |
| `swa` | B=48，T=288，窗口 128 | 相同 Q、窗口 KV 和 sink，校验滑窗 attention 输出 |

每个请求先有 262,144 个历史 token，再追加 1 个验证 token 和 5 个草稿 token。Compressor 采用样例原生支持的 B=32。其余四项使用 B=48。主干与两个单任务对照共用 CPU 生成的数据，输出投影读取双路 attention 的参考输出。

## 先复核已有数据

在仓库根目录运行。只需要 Python 标准库，普通 CPU 机器即可。

```bash
cd benchmarks/dsv41_decode_dsl
python3 report.py
```

## 复测环境

实测环境为 Linux aarch64、Ascend 950、CANN Toolkit 9.3.0（V100R001C12B126）。工具链使用以下版本。

| 组件 | 实测版本 |
|---|---|
| PyPTO-lib 模型 | `953a3d6fb90b5354427b4edb8367e1e3fe22a008`，本分支的基线 |
| PyPTO / PTOAS / PTO ISA | `91a15d499e716b462ab796a65227ba14a00b4ceb` / `v0.79` / `45435c0624c1d0d056bf38aa60d4f56dc0ef3b6b` |
| Simpler | Python 接口源码 `6029dcf98`，A5 HBG 运行库与 SDK 源码 `6fe66a7cd` |
| CANNBotDSL | cannbot-dsl-dev `133c468c` 构建的 `cannbot-dsl==0.8.4` |
| DSL 样例 | cannbot-dsl `e2f51efbaebbe46fe67af6244d6ee1af431fd1ec` |
| A 侧 Python | 3.12.15，Torch 2.12.0+cpu，NumPy 2.5.4 |
| B 侧 Python | 3.11.17，Torch 2.9.0+cpu，torch_npu 2.9.0.post9，启用 CANN 的 NPU profiler |

A 侧需配置可用的 `pypto`、`simpler`、`simpler_setup`、PTOAS 和带设备 STRACE 的**单卡** HBG 运行库。实测 PyPTO 将 A5 的 `host_build_graph_experimental` 选项映射到 `host_build_graph` 运行库；双卡测试使用的 Host 启动对齐库会拒绝单卡运行。B 侧需能导入 `cannbotdsl`、`torch` 和 `torch_npu`，并能导出 NPU profiler trace。参考 [PyPTO-lib 安装指南](../../docs/get-started/installation.md)、[DSL 框架构建指南](https://gitcode.com/cann/cannbot-dsl-dev/blob/133c468c/docs/BUILD.md) 和[实测 DSL 样例仓](https://gitcode.com/cann/cannbot-dsl/tree/e2f51ef/samples)。

## 生成输入和编译

`RUN` 选大容量本地盘，固定输入占用约 11 GiB，另需编译、日志和 profiler 临时空间。`DSL` 指向上述版本的样例仓。`PYPTO_PYTHON` 和 `DSL_PYTHON` 分别为两个环境中解释器的绝对路径。按机器实际安装设置这些变量。若运行环境还依赖自定义 `PYTHONPATH`、SDK 或动态库搜索路径，可以分别用 `PYPTO_ENV`、`DSL_ENV` 指定 Bash 环境脚本；`CANN_ENV` 可指向两侧共用的 CANN 激活脚本。队列执行节点应能访问同一份源码、数据和环境。

```bash
export CANN_ENV=/usr/local/Ascend/cann/set_env.sh
: "${RUN:?设置本次数据目录}" "${DSL:?设置 cannbot-dsl 源码目录}"
: "${PYPTO_PYTHON:?设置 A 侧 Python}" "${DSL_PYTHON:?设置 B 侧 Python}"
export RUN DSL PYPTO_PYTHON DSL_PYTHON
bash run.sh prepare
```

`prepare` 在 CPU 上依次生成分页 KV、模型输入、权重和 golden，再生成 B 侧的样例兼容副本、编译和装配 A 侧子图。原始 DSL 样例仓可以直接复用。B 侧实际 shape 的首次编译、workspace 分配和图捕获在设备计时前完成。

## 同卡测量与读取结果

```bash
: "${TASKQUEUE_DEVICE_CONF:?设置为工作区 performance-task-submit.conf 的绝对路径}"
export RUN DSL PYPTO_PYTHON DSL_PYTHON TASKQUEUE_DEVICE_CONF
bash run.sh submit
```

入口使用 `task-submit --device auto --device-num 1`。同一任务中，每项依次采集 A1、B1、B2、A2 四段，每段取五个设备读数；日志记录队列实际分配的 `TASK_DEVICE`。可在 `prepare`、`submit` 后传入同一组用例名，例如 `swa dual`。用例失败时保留已有数据，继续执行所选的其他用例，并在任务退出时报告失败。

```bash
: "${JOB_ID:?填入 task-submit 返回的任务号}"
python3 report.py --run "$RUN/jobs/$JOB_ID" --job "$JOB_ID" --output "$RUN/jobs/$JOB_ID/report"
```

A 使用每个 invocation 的 AICore 起止时间。B 回放 ACLGraph，用 profiler 中同一回放的首个业务核启动至末个业务核结束的时间跨度；多个核之间的间隔计入整段。文件中的主机同步耗时和 Event 读数可供诊断。主表比较的是两条执行路径各自的设备工作区间。AICPU metadata、主机准备及拷贝单独处理。

## 复查两项异常

- **Compressor 的 1 字节差异。** 准备和测量结束后执行 `RUN="$RUN/jobs/$JOB_ID" bash run.sh diagnose`。脚本找出写回行、请求、位置和 scale 组，再对实际设备 latent 做一次 CPU RoPE、量化和打包。这样可辨别差异在量化发布前还是发布过程中出现。
- **C1A reuse 的设备超时。** `run.sh submit reuse` 使用等长入口；`DSV41_REUSE_ENTRY=packed bash run.sh submit reuse` 改用 packed 入口。两者保留 B=48 和 256K 历史的业务输入。实测两个入口分别返回 `507014`。该用例的复核应结合退出状态、设备日志和 plog，耗时统计只接受有完整四段设备读数的用例。

## 单独复测小批量 mega_mla

B=1 保留每请求 6 个 token、256K 历史、H=64 和双路 K=128+512。以下配置由双方共用，历史 KV 从单位方差 BF16 正态激活用模型的 FP8/FP4 编码器生成。每个规格使用单独的数据目录。

```bash
: "${RUN:?设置此规格专用的目录}"
mkdir -p "$RUN"
echo '{"batch":1,"sequence":6,"history":262144,"cache_distribution":"normal"}' > "$RUN/shape.json"
bash run.sh prepare reuse
bash run.sh submit reuse
python3 report.py --records records/mega_mla_b1/segments.json
```

将 `cache_distribution` 设为 `encoded` 可复现直接生成缓存编码的压力输入。重新准备数据后，`bash run.sh diagnose-mla` 会自动申请一张卡，抓取 Q 投影、缩放后的 Q 以及实际 gather 的 KV，在 CPU 上替换 Q 中间的舍入规则，结果写入作业的 `results/rounding.json`。诊断调用和同步均在独立作业中执行。[中间量复核](diagnose_mla.py)

Engram 残差门可用 `bash run.sh prepare engram` 和 `bash run.sh submit engram` 单独测量。可从其他机器直接运行 `python3 report.py --records records/engram/segments.json` 复算已归档结果。
