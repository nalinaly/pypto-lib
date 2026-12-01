# 三个前处理子图的同卡对照

三项均使用 B=48、每请求 1+5 个 token、T=288。K 和 AttnPrologue 在每请求 256K 历史的分页缓存中散写当前 token。QW 没有缓存输入。A 运行 PyPTO-lib 生产子图和 Simpler HBG。B 调用官方 CANNBotDSL 样例公开入口。两个实现读取同一份权重、激活、RoPE 和物理行号。

| 子图 | 卡 | A1 | B1 | B2 | A2 | A 十次均值 | B 十次均值 | 共同参考 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| indexer_prologue_qw | 4 | 29.119 | 19.160 | 18.743 | 29.091 | 29.105 | 18.952 | 通过，B 耗时下降 34.89% |
| indexer_prologue_k | 3 | 31.641 | 23.236 | 23.282 | 31.690 | 31.666 | 23.259 | FP4 半值舍入有差异，耗时仅供诊断 |
| attn_prologue | 5 | 85.721 | 76.265 | 75.917 | 88.968 | 87.344 | 76.091 | Q 和 KV 超过共同阈值，耗时仅供诊断 |

单位为 µs，每段五次，预热排除。A 取单次调用的 L0 AICore wall。B 取同次 ACLGraph 重放的首个业务核开始到末个业务核结束的跨度，含中间间隙。QW 和 AttnPrologue 的 B 图各有一个 MIX 核，K 有两个核。主机数据准备、静态 NZ 转换、编译和分配均在计时前完成。每段结束后回读设备结果。[QW 紧凑记录](records/qw.json) · [K 紧凑记录](records/k.json) · [AttnPrologue 紧凑记录](records/attn.json)

## 输出边界和契约差异

- **QW** 从 BF16 hidden、MXFP8 QR 做两路投影，输出 RoPE 后的 MXFP4 Q、E8M0 scale 和 FP32 head weight。两端 589,824 个 Q 字节、36,864 个 scale 字节均与 DSL 公开 CPU 参考完全相同。A 的生产投影先将 weight 写为 BF16，再用设备算子乘 1/64 并输出 FP32，这一步计入 A 时间；与共同 FP32 参考的最大绝对误差为 0.000122，B 为 0.000000101。
- **K** 从 BF16 latent 经投影、RMSNorm、RoPE，散写分离的 MXFP4 和 E8M0 页池。A 在 E2M1 正好处于两档中点时取偶数码，B 取绝对值较低的档位。18,432 个写入字节中恰有 186 个字节受此影响。将相同 CPU 中间值用两条规则分别编码后，两个设备输出分别与其参考逐字节一致。两侧 1,152 个 scale 字节完全相同，全部未写区域保持初值。
- **AttnPrologue** 从相同的已量化 MXFP8 hidden 开始，到 RoPE 后的 Q、归一化 BF16 QR 及写后的整个窗口 KV 为止。A 在投影、归一化的中间步骤有 BF16 舍入；公开 DSL 参考在 FP32 归一化后直接量化 QR 并投影 Q，KV 分支也在 FP32 中继续归一化、旋转和量化。B 对 A 的 CPU 参考有 811,300 / 9,437,184 个 Q 超出 `atol=rtol=0.02`，窗口另有 668 个 payload 元素和 18 个 scale 超差。B 用公开的 `golden_chunks` 单独复核，全部 Q、QR、辅助 dQR 与写入区均通过，未写的缓存字节保持初值。B 的辅助 dQR 在 PyPTO 模型子图没有对应业务输出，额外校验只归入 B 自身参考。[独立参考生成](native_attn.py) · [校验边界](verify.py)

## 复测

依赖和环境变量沿用[主基准说明](../README.md)。`RUN` 为本规格独立的本地目录，`DSL` 指向固定版本的样例仓；`PYPTO_ENV`、`DSL_ENV`、`CANN_ENV` 按主说明配置。已有同规格的主基准输入可直接复用；首次准备会在 CPU 上生成共用输入、两侧参考、三个已装配的 HBG。A 环境需能导入 DSL 官方 CPU 参考的依赖 `pytest`。

```bash
cd benchmarks/dsv41_decode_dsl/prologues
export RUN DSL PYPTO_PYTHON DSL_PYTHON TASKQUEUE_DEVICE_CONF
bash run.sh prepare
bash run.sh submit qw
bash run.sh submit k
bash run.sh submit attn
```

每项单独申请一张卡并按 A1、B1、B2、A2 连续执行。执行器检查队列的 `TASK_DEVICE`。每个任务在 `$RUN/jobs/$TASKQUEUE_TASK_ID/results/<用例>.json` 内记录四段原始读数及双方精度；共同参考失败会保留为 `common_reference_passed=false`，自己的独立参考失败则中止作业。
