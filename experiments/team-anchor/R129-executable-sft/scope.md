# R129｜可执行推理的对照与创新边界

R129 检验同一小模型能否学会把题中数字和中间寄存器绑定到短算术指令，由确定性执行器求值，并在质量配平后缩短有学习信号的慢组。这里的「模型原生动作」指正式模型亲自选择并提交指令。执行器评估指令，原生 MTP 在同一 checkpoint 内预测候选 token。可执行性只证实引用、算术和语法，语义正确率仍须用独立留出题检验。R128 的 2.23× 只量化了训练标签缩短，采用新标签训练后的生成质量仍未知。即便该幅度能完全兑现为某阶段墙钟加速，这一阶段也须占原总时长约 91%，才可能单独把全流程提速 2×。[R128 原始记录](https://github.com/CK-NOMI/idea/blob/8e912685151e0e8725fcaee69cb244d9ce25d5a1/experiments/team-anchor/R128-structural-speedup/report.md)

## 前人已经验证的机制

- **学习执行程序求解词题。** MathQA 的监督式 Seq2prog 已使用题中数字 `n0`、常数以及上一步运算结果 `#0` 构建可执行程序，例如 `square_area(n0) divide(#0,n1)`。PAL、PoT 已把数学推理写成可执行程序并交给解释器。紧凑字符编码与严格输入绑定可作为实验设计变量。[MathQA](https://aclanthology.org/N19-1245/) · [PAL](https://proceedings.mlr.press/v202/gao23f.html) · [PoT](https://arxiv.org/abs/2211.12588)
- **学习何时及如何调用工具。** ToRA 已用交互轨迹做模仿学习，ToRL 和 ReTool 已通过可执行结果训练工具调用策略。相同计算器下的普通可执行程序 SFT 是表示实验主对照。若升级成多轮交互 RL，加入同模型、同执行器、同预算的 Tool-RL，再报告跨模型的公开能力坐标。vLLM Speculators 也已提供在 GSM8K 上重新训练 Qwen3.5 原生 MTP 并拼回同一 checkpoint 的脚本。[ToRA](https://arxiv.org/abs/2309.17452) · [ToRL](https://arxiv.org/abs/2503.23383) · [ReTool](https://arxiv.org/abs/2504.11536) · [原生 MTP 重训练示例](https://github.com/vllm-project/speculators/blob/main/examples/train/mtp_qwen3_5_9b_gsm8k_online.sh)
- **语法与原生 MTP 共用一个验证块。** Grammar-as-a-Drafter 已把 MTP 与语法补齐放到同一行验证，并跳过固定语法位点的 logits。作者对 Qwen3.5-0.8B 贪心固定 JSON、TPU 后端，在并发 1/4/64 相对调优 MTP 分别报告 2.68×/1.85×/1.14×。这是跨实现能力坐标，CUDA 上的数学训练速度须重测。XGrammar 的逐位置 mask、回滚和 jump-forward 也已有实现。[GaaD 方法与表 1](https://arxiv.org/html/2611.28349v2) · [XGrammar 引擎集成](https://github.com/mlc-ai/xgrammar/blob/main/docs/using_xgrammar/engine_integration.md)

## 同一政策和同一任务上的比较

1. **辨别学习与编码。** 固定模型起点、训练题、可训练参数和计费预算，比较自然语言、常规可执行算式或程序、紧凑指令三种训练标签。按固定留出题报告总体和最弱分区正确率、执行有效率、覆盖及回退；对格式合法但算错的答案仍完整计错。回退只使用生成时可获得的信息，计入生成和执行时间。另报同一训练标签的冻结提示基线。
2. **辨别 SD 与语法。** 固定已训练 checkpoint、正式采样策略、语法、工具和提交条件，比较同格式语法约束 AR＋jump-forward、调优 Lookup、原生 MTP、MTP＋GaaD，给出相同并发和批大小下的墙钟、生成/验证/回退以及有效组吞吐。GaaD 强制规范分词会改变后续模型条件分布。若主张保真，先明确定义以逐位置掩码得到的 AR 政策，在唯一合法 **token** 时常量提交，其他位点仍按正式分布验证或回退。全序列条件于语法合法是另一个分布；应为规范化政策单报质量并让各臂共同使用。语法检查在已提交的前缀上运行。[精确 SD](https://proceedings.mlr.press/v202/leviathan23a.html) · [GaaD 分词漂移](https://arxiv.org/html/2611.28349v2#S3.SS5) · [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047)
3. **辨别真正的双向作用。** 只有表示过质量门，再用同一批区域更新和控制预算，比较真实验证反馈、普通提交进度以及不使用反馈三种正式聚合决策。必须观察到最终更新发生改变，并用下一轮实测检验成本变化。普通 HFL＋相同表示和强 SD、可委托同位置和同权限的 flat 都取得同样的工具、缓存与规则。若 flat 复现全部增益，或事后联合上界已低于目标，就停止把该机制作为 HFL × SD 主张。[R128 联合上界与平坦重放边界](https://github.com/CK-NOMI/idea/blob/8e912685151e0e8725fcaee69cb244d9ce25d5a1/experiments/team-anchor/R128-structural-speedup/theory.md)

固定单适配器试验可把标准 LoRA 的 `BA` 合并入正式模型 shard，保留并盘点原 `mtp.*` 张量，在同一物理 checkpoint 上做 AR 与 MTP 加载自检。R125 的导出仅替换最终 RMSNorm。vLLM v0.17.1 的目标类标注 `SupportsLoRA`，原生 MTP 类没有该标注。源代码检查不足以确认动态适配器与 MTP 的组合等价，需记录合并数值、验证接受率和实际加载结果。进入联邦才登记聚合的是矩阵增量还是因子，分别平均 A、B 一般不能复现平均 `BA`。[固定目标端源码](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/model_executor/models/qwen3_5.py) · [固定 MTP 源码](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/model_executor/models/qwen3_5_mtp.py) · [LoRA](https://arxiv.org/abs/2106.09685) · [FLoRA](https://arxiv.org/abs/2409.05976)
