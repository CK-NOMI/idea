# R126 文献核对与验证反馈的强对照

2026-11-29 核查一手论文、当时版本与仓库历史。CK-NOMI/idea 起点为 R125 归档提交 `b49413de6889ea703b1ed5a811a58ebd116ec627`。这是一轮针对性对照核查，未做系统综述或全文穷尽查重。R125 的实际原生 MTP、同权委托和等权重反例构成本轮先验边界。[R125 报告](https://github.com/CK-NOMI/idea/blob/b49413de6889ea703b1ed5a811a58ebd116ec627/experiments/team-anchor/R125-math-pilot/report.md)

## 与正式模型更新有关的直接近邻

| 原始工作 | 已有贡献与需要保留的强对照 |
|---|---|
| SPARK v2，2026-10-14 | 该预印本早期名为 SpecRoll，同一 arXiv ID。当前版使用真实验证遗漏反馈在线修正同 GRPO 组内的草稿预测，保留正式策略的训练程序。仅证明验证反馈可以改善起草器，已经重复这一对象。[SPARK](https://arxiv.org/abs/2608.04962v2) |
| Verification-Aware Training，2026-08 | 每训练步模拟验证，以真实位置的接受/拒绝模式为草稿监督，并对首拒后位置动态降权。正式目标模型保持固定。按接受位置给辅助学习权重已有直接方案。[VAT](https://arxiv.org/abs/2608.30135) |
| Acceptance-Aware Draft Model Training v2，2026-11-10 | 对 greedy 用期望接受长度，对随机采样用考虑顺序依赖的窗口总变差，并可直接将模拟接受量作为草稿 GRPO 奖励。单纯对接受率、EAL、WTV 或它们的梯度做联邦归约距离不足。[Acceptance-Aware](https://arxiv.org/abs/2609.24150v2) |
| Fed-GRPO，2026-10-08 | 用数学回答的奖励标准差调整正式模型聚合，使用区域/全局奖励差调整学习目标，并以统计量分配通信预算。验证反馈选正式更新须和此类同成本非 SD 信号比，尤其是每题的组方差和区域质量。[Fed-GRPO](https://arxiv.org/abs/2610.11502) |
| EfficientRollout v2、S³R v2 | 前者以当前策略的量化副本进行自投机，联合控制动态批次与草稿长度。后者对同一正式策略用稀疏注意力起草和稠密校验，明确四答组的联合分布条件。两者均已在 RLVR 检验同策略或同质量加速，是比固定 MTP K 更强的研究对照。[EfficientRollout](https://arxiv.org/abs/2606.18967v2) · [S³R](https://arxiv.org/abs/2610.13202v2) |
| NgramRL，2026-10-23 | 重用同题最近 rollout 作为免独立草稿的提议，以接受长度和目标补采 token 预测预取分支。R125 的请求内 Lookup 不是这条跨轮基线。缓存持有和失效必须按真实版本与合法数据驻留分别记账。[NgramRL](https://arxiv.org/abs/2610.32881) |

## 随机带、数值与通信的重合边界

- 固定种子的跨 drafter 输出一致已有通信无关耦合方案。DICE 在采样前固定随机带，用它指导精确 SD 构树和异步预取。Gumbel Substitution 将共享随机带用于异构分布式 RL 的 sampler–trainer 差异，按采样器给定上下文重算训练器 token；此结论不能自动推广到被替换 token 后整条轨迹或四答奖励组。随机带用作同分支反事实对照，比把它包装成新的架构稳妥。[Coupling without Communication](https://arxiv.org/abs/2408.07978) · [DICE](https://arxiv.org/abs/2611.27891) · [Gumbel Substitution](https://arxiv.org/abs/2611.27375)
- 精确路径的数值与状态问题需要不同诊断。LLM-42 用固定形状快速验证及回滚，裁决动态批次同等精度下的不确定性。TMLR 的精度研究表明顶二 logit 间隔及计算形状都可能改变 greedy。11 月的处理器合同研究表明错误可来自访问未验证前缀及回滚遗漏。需要逐前缀确定 p/q、共同精度、EOS/bonus/回退、状态的实际依赖。R125 的 AR/AR 自对照退化与这些机制相容，未定位其唯一根因。[LLM-42](https://arxiv.org/abs/2601.17768) · [Greedy Decoding Is Not Precision-Invariant](https://arxiv.org/abs/2609.26621) · [Testing Processor Contracts](https://arxiv.org/abs/2611.04042)
- CGSpec（11 月 23 日）按 p/q 分歧调整推测预算，按重叠时间与返回时延给边云验证排序。FlexSpec 已使固定边端草稿兼容共享主干和演化的云 PEFT 目标。DISCO 在服务器复算草稿分布，无需传完整词表仍保真。D-cut 按跨请求的置信度与真实部署成本剪验证深度。独立运行的推测深度、缓存或带宽机制须先超过这些最适用的功能对照，再讨论反向影响正式学习。[CGSpec](https://arxiv.org/abs/2611.30455) · [FlexSpec](https://arxiv.org/abs/2601.00644) · [DISCO](https://arxiv.org/abs/2610.35957) · [D-cut](https://arxiv.org/abs/2607.14647)

## 仓库内已覆盖的问题

A/R12 的截止参与校正已经写出条件在目标 token 的接受率。R27 与 R28 讨论用同一草稿投票选择版本所产生的条件分布和联合独立问题。JVT 已对联合 p/q 的验证轨迹求导，并有用普通 AR 路径作无偏估计的对照。R49/R50 已做保持质量的补偿子空间、联合曲率和分层优化。R59 已明确稳态验证块起点分布、完整导数，以及只优化窗口 EAL 可能错排长期成本。R77 延迟更新以保留内生浅层资产，R86 研究部分聚合下的版本验证。R125 的同委托 flat 反例适用于任何允许完全相同局部状态、消息、顺序、随机流和计算的方案。以上结果一起约束新主张。[仓库 README 历史索引](https://github.com/CK-NOMI/idea/blob/b49413de6889ea703b1ed5a811a58ebd116ec627/README.md) · [JVT](https://github.com/CK-NOMI/idea/blob/b49413de6889ea703b1ed5a811a58ebd116ec627/experiments/team-himerge/R03/record.md) · [R59](https://github.com/CK-NOMI/idea/blob/b49413de6889ea703b1ed5a811a58ebd116ec627/experiments/team-far/R59/record.md)

## 一个必须超过的负控

考虑标准单草稿因果块 SD。固定正式策略 p、合法提议 q、版本、解码政策与起草/验证随机流的独立性。令 y 为已提交 token，a 为接受位，d 为该位置的草稿。达到该位置时，已接受草稿前缀等于已提交前缀。设 m(x)=min(p(x),q(x))，ρ=1−Σm(x)。

- 接受时的联合质量为 `P(a=1,d=x,y=z) = 1{x=z} m(z)`。
- 拒绝时的联合质量为 `P(a=0,d=x,y=z) = (q(x)−p(x))₊ (p(z)−q(z))₊ / ρ`。ρ 为零时拒绝分支无质量。
- 因此先取得 AR 的 y，接受位的条件概率是 `m(y)/p(y)`。若接受，设 `d=y`。若拒绝，从归一化 `(q−p)₊` 生成 d；然后在拒绝草稿前缀上按真正的 q 继续采原本已草拟、但没有提交的后缀。接受满块的 bonus 使用下一个已提交 AR token，EOS 与长度上限使用同一政策。

用上述因果过程逐位置相乘。每个到达位置的提交边际为 p，联合核与标准 SD 的接受或拒绝联合核相同。bonus 的边际也是 p。于是一次 AR 轨迹和相应条件重放与真实 SD 的离散联合定律相同，含草稿、接受/失败点、块边界和提交轨迹。重复独立随机流可扩到独立回答组。这个结论扩展了仓库 A/R12 的单步后验，是标准最大耦合的条件分解。尚未查到在联邦后训练中将该完整重放当成同预算基线的直接先例。[Leviathan 等，标准 SD](https://proceedings.mlr.press/v202/leviathan23a.html) · [A/R12](https://github.com/CK-NOMI/idea/blob/b49413de6889ea703b1ed5a811a58ebd116ec627/README.md#L235)

当执行者已有同版的 p/q、合法前缀、可得状态和足够计算时间时，验证离散事件本身不足以构成不可替代的统计信号。反例也划清了信息条件。二元 `p=(1/2,1/2)` 固定，`q_a=p` 与 `q_b=(1,0)` 产生完全相同的 AR 提交 token 法则，接受率分别为 1 和 1/2。只观测提交 token 且无 q 访问权的决策者不能区分。真实 MTP 的私有状态、带宽、时限、后续探测成本以及 GPU 到达/绑批/回退墙钟都可能改变重放的实际价值，不能从数学等价推出物理等价。若只需按轨迹拟合接受或拒绝点，正式提交 token 位置上的 `p(y),q(y)` 足够采样接受位；只有重构已拒绝草稿 token 和未提交后缀时，才需要额外的残差采样和 q 查询。该结论适用于标准左到右单路径，提议可依赖块起点、深度和提议前缀。树选择、共享随机流、状态不一致、版本看过本组草稿后才选择及浮点错误须重新定义合同。

## R126 精确 CPU 核验

执行 `python3 -B code/reverse_verifier.py --out results/reverse-verifier-exhaustion.json`。独立枚举先起草再验证、先 AR 后条件重放两种联合分布。词表 3 个 token，含 EOS；草稿宽度 1 和 2，长度上限 3 和 5；核分别全正、有零、点草稿。12 项组合涵盖 1,037 个联合原子，每项联合总变差严格为零，bonus、EOS 接受、达到长度上限和拒绝回退都有显式覆盖。这里只验证有限分数模型的联合律，未运行真实 LLM、通信或收益测量。[可执行脚本](code/reverse_verifier.py) · [原始结果](results/reverse-verifier-exhaustion.json)

若后续候选只是以离散验证事件改变聚合，普通 AR 加条件回放应作为强值对照，按同样的过滤、拟合、候选、训练质量和字节数配对。真实 SD 需要靠自然产生该信息所节省的查询成本、服务时间或合法数据可得性来赢。单纯把接受率作为新奖励，或在同一硬件给平坦基线禁止使用已有边端状态，都无法支撑双向机制。同步分叉的前瞻结果仍须同时证明正式更新不同，反向收益超过探测成本，且相同边缘委托下还有无法复现的实际资源差异。
