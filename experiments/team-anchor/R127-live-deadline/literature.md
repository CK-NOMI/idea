# R127 文献对照｜验证反馈在截止时点的可观测性

资料核对于 2026 年 11 月 29 日。CK-NOMI/idea 的前一轮最终提交为 `b579a6a5c5682d29b497cdd4c3fbedd50ac72974`，随后 `7dae301304ffae0c584bab4b21d238610e061020` 冻结本轮协议。R126 在已有正式轨迹给定后做条件重放。本轮检查另一项更直接的限制：在同一真实前端接收事件和硬截止点，普通已提交推进信息是否已经包含所称的验证接受信息。[R126 文献与重放](../R126-sync-decision/literature.md) · [R127 协议](protocol.md)

## 固定实现的可观测量

- vLLM 0.17.1 的调度器在一次有已调度草稿、且输出非空的单请求更新中，用**裁切前**模型返回的 token 数减 1 记为接受数。它先记录验证统计，再逐 token 执行停止条件并删除该步剩余 token，最后填写 `EngineCoreOutput.new_token_ids`。R125 使用的 GDN 兼容补丁修改 GPU runner 和注意力后端，调度器的这一记账顺序未改动。于是非终止推进事件的接受数可由每请求每步的提交 token 数减 1 恢复。对原生 K=1，提交 2 个 token 足以推出接受 1 个。单 token 的终止步可兼容两种观测，因为接受的 draft 后的 bonus 可能被 EOS 或长度上限裁去。单 token 的推进也无法单凭计数区分无草稿与拒绝，所以草稿分母须单独审查。[v0.17.1 验证统计与停止次序](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/sched/scheduler.py#L1318-L1360) · [逐 token 停止裁切](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/sched/scheduler.py#L1557-L1573) · [本地补丁清单](../R125-math-pilot/environment/vllm-0171-gdn.json)
- 这个判别依赖真实引擎步边界。vLLM 前端可合并相邻 streaming delta，HTTP 文本块也可受解码器缓冲影响。v0.17.1 的统计按引擎步全局汇总并送往其中一个前端，使用单一前端时应看到所有参与计数的请求。若共享实例还有未观测请求，单个前端的提交进度与全引擎统计可能属于不同集合。若两类信息经不同路径到达，截止点按各自的**可消费时间**处理。较新 vLLM 已有 per-request 接受统计与开关。[输出收集合并](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/engine/output_processor.py#L45-L72) · [统计只送一个前端](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/core/sched/scheduler.py#L1480-L1511) · [较新 per-request 统计接口](https://docs.vllm.ai/en/v0.32.0/features/speculative_decoding/acceptance_metrics/)
- “每轮接受前缀再推进一个 token”的数学结构属于已有精确采样。LAPS-SD 明确用接受长度加一估计单轮进度，并用运行中接受率和长度估计安排推理请求顺序。R127 的检验落在调度器具体提交语义、停止裁切、同接收时刻和正式模型动作能否因此改变。[精确投机采样](https://proceedings.mlr.press/v202/leviathan23a.html) · [LAPS-SD，IJCAI 2025](https://ijcai.org/proceedings/2025/951)

## 最接近的竞争问题

| 一手研究 | 已有能力与 R127 必须排除的替代解释 |
|---|---|
| ARC，2026-11-22 | 用部分运行观测做同步 GRPO 组粒度准入、早期补位和遇不确定组延期完成。作者报告 98.9% 恢复最终会保留的组。即使没有专用验证计数，普通进度也能指导同步训练资源；其不同组处理策略也不等于固定全组在策略训练的联合律。应同时保留固定组全完成合同和可比的早期进度强基线。[ARC](https://arxiv.org/abs/2611.29156) |
| RollPacker，NSDI 2026；Laminar，EuroSys 2026；Pool Aware Staleness，2026-09-29 | RollPacker 用按长度重排与端到端资源调度降低同步长尾。Laminar 流水化细粒度权重同步，Pool Aware 则按 rollout 阶段控制策略滞后。单独消除等待、调整何时发权重、或预测在不同阶段的陈旧性均有强对照。供应两条真实正式动作和达到质量代价之后，方可声称同步机制有增量。[RollPacker](https://www.usenix.org/conference/nsdi26/presentation/gao-wei) · [Laminar](https://i.cs.hku.hk/~cwu/papers/gmsheng-eurosys26.pdf) · [Pool Aware Staleness](https://arxiv.org/abs/2609.36830) |
| FedBuff，AISTATS 2022；Fed-GRPO，2026-10-08 | FedBuff 对异步更新进行缓冲聚合，Fed-GRPO 用奖励波动调整正式参数聚合权重并分配通信。验证信号作用于正式更新的净增量必须超过等预算的进度、奖励、队列、版本/陈旧规则。对照还应具有相同物理拓扑和边缘委托权限。[FedBuff](https://proceedings.mlr.press/v151/nguyen22b.html) · [Fed-GRPO](https://arxiv.org/abs/2610.11502) |
| SPARK v2，2026-10-14；NgramRL，2026-10-23；CGSpec，2026-11-23 | SPARK 用目标验证反馈纠正 rollout 草稿，通过验证保持正式策略；NgramRL 以近期 rollout 产生草稿，并从验证结果指引预取；CGSpec 以 draft–target 一致性和重叠感知调度边云验证。提议或验证内部信号早于结果本身已有推理系用途。若本项目的内信号只改草稿、验证队列或请求优先级，正式联邦更新的贡献尚未出现。[SPARK](https://arxiv.org/abs/2608.04962v2) · [NgramRL](https://arxiv.org/abs/2610.32881) · [CGSpec](https://arxiv.org/abs/2611.30455) |
| SpecDec++；AdaptiveSpec；SpecKV；Only Accepted Tokens Count | 条件接受预测、target margin、滚动接受率、草拟置信度与压缩信息均已有引擎调度研究。接受数也无法单独预测实际总时，目标验证是否转为算力受限需要真实剖析。若要挑战 R127 的冗余反例，可以测拒绝候选位上的 target 分数、草稿/验证独立完成时刻或在途 GPU 阻塞，且先消去同成本正式 logits 与普通负载信号可复现的部分。AdaptiveSpec 的部分方式是有损、不能替代 exact rollout 合同。[SpecDec++](https://arxiv.org/abs/2405.19715) · [AdaptiveSpec](https://arxiv.org/abs/2609.02897) · [SpecKV](https://arxiv.org/abs/2605.02888) · [能耗与硬件剖析](https://arxiv.org/abs/2610.40287) |

## R127 的否决条件

给定同一截止时点和同一可用事件，若接受统计是普通进度的确定性函数，它无法改变任意以相同目标评价的最优正式动作。若残差只来自停止裁切、丢失步边界或延迟上报，先公开其状态范围与真实获取成本。预测剩余时长的收益也不能替代正式早/晚分叉的同质量工期。只有同成本下真正提前到达且不能由普通进度与合法重放恢复的观测，才进入两条正式动作的 Oracle。允许同等边缘委托的平坦协议若可重放同一信息和动作，拒绝层级独有的结论。
