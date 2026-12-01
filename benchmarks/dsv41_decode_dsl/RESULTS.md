# DSV4.1 decode 在 A5 上的设备侧耗时

全部 12 个算子、13 个用例的设备耗时与精度边界见[全量对照表](ALL_OPERATORS.md)。

2026 年 12 月 1 日，五项单卡对照中有四项在同一次设备分配下完成 A/B。输出投影与 HC post 融合时，PyPTO-lib 用时 146.90 µs，DSL 样例加独立 HC post 用时 209.36 µs。C2A Compressor 加 cache 发布时，DSL 用时 18.04 µs，PyPTO-lib 用时 50.05 µs。C1A reuse 的 DSL 主核两次返回 507014，无法计算该项的性能差。

## 配置与输入

| 组件 | 实测版本 |
| --- | --- |
| PyPTO-lib | `953a3d6f` |
| PyPTO、PTOAS、PTO ISA | `91a15d499`、0.79、`45435c062` |
| Simpler | Python 运行时源码 `6029dcf98`，A5 HBG 原生运行库构建源码 `6fe66a7cd` |
| CANNBotDSL | cannbot-dsl-dev `133c468c`，wheel 0.8.4 |
| DSL 样例 | cannbot-dsl `e2f51ef` |
| 设备环境 | CANN Toolkit 9.3.0，Linux aarch64，目标 `dav-3510` |

- 正式任务 `task_20261201_163446_8387751240` 获配设备 5。SWA、双路 attention、输出投影和 C1A reuse 均为 B=48。每请求 1 个验证 token 加 5 个草稿 token，共 T=288。Compressor 双方均采用其 DSL 原生支持的 B=32、T=192，一次处理整批。
- 每请求从第 262,144 个位置开始追加 6 个 token，页池为其预留空间。C1A 压缩率为 1，滑窗读取 128 行，双路 attention 再读取 512 个无重复的已选历史位置。页表打乱并保留第 0 页。单任务 attention 使用主干 CPU 参考生成的 Q 和更新后的滑窗 KV。输出投影使用双路 attention 的参考输出。压缩位置来自固定随机样本，因此结论对应本次访问分布。[固定输入构造](data.py)
- Q 有 64 个头，每头 512 维，RoPE 为 64 维，模型 hidden size 为 5120。窗口行 544 字节，压缩 KV 行 320 字节。Compressor 的压缩率为 2、state 容量为 8，每个请求发布 3 行。[Compressor 输入](make_comp.py)

## 设备计时

每个 case 依次运行 A1、B1、B2、A2，每段保留 5 个设备读数，每侧 10 个。A 取 Simpler HBG 的 `chip.run.runner_run.aicore_wall`，剔除首个正确性检查启动，保留设备调度耗时。B 对通过校验的固定 ACLGraph 另外采集 5 次 profiler 重放，按每次 `MODEL_EXECUTE` 分组，从首个业务核开始计至最后一个业务核结束，含核间间隔。A 对可变输入在计时调用前恢复初态。B 的独立 profiler 循环复用同一张图、输入和输出缓冲；在前一轮重放后已做数值校验，采集五次重放的过程中未逐次重置状态。本次 Compressor 的起点是偶数，发布组由本批相邻 token 配对。两个执行器使用各自的设备时钟口径。主机调用、编译、H2D/D2H、图捕获及单任务 DSL attention 的 AICPU metadata 准备均在计时范围外。

| 对象 | A1 µs | B1 µs | B2 µs | A2 µs | PyPTO 均值 µs | DSL 均值 µs | DSL 耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 输出投影 + HC post | 147.56 | 208.69 | 210.04 | 146.24 | 146.90 | 209.36 | +42.52% |
| C2A Compressor + 发布 | 49.92 | 18.06 | 18.03 | 50.19 | 50.05 | 18.04 | −63.95% |
| C1A reuse 主干 | — | — | — | — | — | — | DSL 超时 |
| 双路稀疏 attention | 88.52 | 67.98 | 68.02 | 87.75 | 88.13 | 68.00 | −22.84% |
| SWA attention | 33.04 | 25.53 | 25.39 | 33.22 | 33.13 | 25.46 | −23.16% |

变化按未舍入的两侧均值计算，公式为 `100 × (DSL / PyPTO − 1)`。归档保存了 A 的原始纳秒数及其首个检查启动，B 的核名、相对首核的起始时间和核耗时，以及每段的校验结果。从本目录运行 `python report.py` 可直接复算；在命令末尾加 `--output DIR` 可导出 80 个读数和汇总。[设备读数](records/samples.csv) · [原始分段记录](records/segments.json)

## 数值与融合边界

- **输出投影 + HC post。** 两侧使用相同的 NG=8、FP8 WoA/WoB 及权重 scale，均输出 FP32 residual。公式为初始的 post mix 乘以投影结果，再以 FP32 乘加依次合入四路 residual。两侧与参考的最大绝对误差均为 0.02914，5,898,240 个值中有 76 个超出逐点阈值 `0.01 + |ref|/128`，满足允许 0.5% 的模型门槛。DSL 的投影核均值 190.77 µs，HC post 为 18.57 µs；投影核单独耗时已超过 PyPTO 整段。[DSL 接线](fused_dsl.py) · [设备尾处理](tails.py)
- **C2A Compressor + 发布。** 计时包含 KV 与 gate 投影、池化、RMSNorm、state 更新，以及有效 latent、RoPE 量化和压缩 cache 写回。DSL 原生 `pr221_decode` 耗时 15.26 µs，发布核 2.76 µs。两侧的有效 latent 及完整 state 均通过数值校验。DSL 发布的 96 行 cache 与参考逐字节一致。PyPTO 发布的 30,720 字节中有 1 字节不同，位于请求 9、绝对位置 262145、scale 组 19。实际 BF16 scale 为 0.609375，参考为 0.61328125。独立复核显示，该行设备 latent 有 4 个 BF16 值与参考不同；用设备 latent 重新执行 CPU RoPE、量化和打包，全部 30,720 字节与设备写回一致。[差异证据](records/diagnostics.json) · [复核代码](diagnose_cmp.py)
- **两个单任务 attention。** 双方逐元素检查 BF16 输出；全部 9,437,184 个元素均满足 `|actual − ref| ≤ 0.003 + 0.03 × |ref|`。DSL 样例中两处流式压缩存储使用 0.8.4 的寄存器 API 适配，保留目标缓冲、偏移、mask 和归约顺序。[DSL 入口](dsl_cases.py)
- **C1A reuse 主干。** A 运行模型原有的 Q/KV 投影、窗口发布和双路 attention。9,437,184 个 attention 输出中有 2 个超出 `0.01 + 0.01 × |ref|`，通过 1% 的允许比例。更新窗口行与 golden 有 2 个字节不同，payload 和 scale 均满足各自误差界限，未写区域逐字节一致。设备 2 的 packed 入口和设备 5 的等长入口在首轮设备同步均报告 507014。plog 分别指向 `mega_mla_with_seqlens` 和 `mega_mla` 设备核，记录为 AICore 执行超时；内部阻塞位置待定位。[分段校验](records/segments.json) · [超时摘录](records/diagnostics.json)

## 小批量 mega_mla 和 Engram 残差门补测

| 对象 | B / T | 设备 | A1 µs | B1 µs | B2 µs | A2 µs | PyPTO µs | DSL µs | DSL 耗时变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mega_mla，单位方差历史激活 | 1 / 6 | 6 | 55.75 | 54.12 | 54.60 | 55.01 | 55.38 | 54.36 | −1.84% |
| engram_gate，无图像 mask | 48 / 288 | 5 | 44.38 | 11.65 | 11.66 | 44.34 | 44.36 | 11.66 | −73.73% |

- **mega_mla** 沿用 64 个头、头维 512、每请求 256K 历史，以及窗口 128 加压缩 512 个位置。两侧均从 hidden 开始，到 attention 输出与滑窗写回结束。四段各 5 次；全部 196,608 个结果通过原阈值，DSL 最大绝对误差为 0.0090332，滑窗更新逐字节一致，其他行原样保留。1.02 µs 的差值来自这次单卡小批量对照。[分段读数与校验](records/mega_mla_b1/segments.json)
- **Engram** 使用投影后的 4 份 key 与共享 value。两侧输入代表相同数值。PyPTO 原生以 FP32 读写 residual，并在写回前舍入 BF16；DSL 原生以 BF16 读写。PyPTO 使用模型 T≥256 的成对处理路径。两侧逐元素验证了 5,898,240 个输出，最大绝对误差均为 0.0078125。结果涵盖这两种接口的访存差异。[分段读数与校验](records/engram/segments.json)

### 同一 mega_mla 规格的精度边界

直接生成非零 FP8/FP4 缓存编码及 scale 的压力输入，在 B=1 也能完成设备调用。该输入的 DSL 输出有 73,652 / 196,608 个元素超过原阈值，滑窗仍逐字节相等。双方使用模型量化器处理 BF16 历史激活生成的输入则全量通过。原始 B=48 的两次超时仍单独记录。[压力输入校验](records/mega_mla_b1/encoded-cache.json)

在独立的设备重放中，实际 gather 的 393,216 个窗口元素和 1,572,864 个压缩元素都与 CPU 逐元素相等。把 DSL 设备导出的 Q、KV 直接交给 CPU 复算 attention，输出平均绝对误差为 0.000000372。在 WqB 之前，PyPTO 的参考流程将 Q 的 RMSNorm 结果舍入 BF16 后再量化，DSL 直接从 FP32 量化。固定投影权重、上游累加值和归一化公式，只插入这一次 BF16 舍入，预测的 Q 投影相对 DSL 设备的平均误差由 0.000000207 上升为 0.007986。将模型 Q 代入同一份已 gather 的 KV，attention 输出平均变化 0.01762，与压力输入观测到的平均差 0.01746 接近。[设备中间量对照](records/mega_mla_b1/rounding.json)
