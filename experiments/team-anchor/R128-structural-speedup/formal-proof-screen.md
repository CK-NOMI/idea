# Lean 静态筛查｜按编译诊断提前停止，原始尾段有多长？

## 测量

使用 APRIL 的四个固定测试分片，共 1,835 条经修改而出错的 Lean 源码。论文数据包括改变定理、替换 tactic 和模型重写一行或末尾数行。这是失败样本富集的离线语料，没有现成的成功 rollout、采样策略、GPU/NIC 时间或训练日志。用 R128 同一官方 Qwen tokenizer 处理每条代码，未执行包内 Lean 源码。[APRIL 数据卡和固定修订](https://huggingface.co/datasets/uw-math-ai/APRIL/blob/60a261c7b50364cf95109216e6c7728f573e7d62/README.md) · [APRIL 论文](https://arxiv.org/abs/2602.02990)

仅纳入源码指定行和归档摘录严格匹配、有可定位的顶层 `theorem`、`lemma` 或 `example` 以及 `:= by` 界标、错误行后没有其他可识别顶层定理声明的条目。只计算 `by` 后的代码 token。最宽松的策略免费在报错行开始时停止，另一策略免费在该行结束时停止。这里已事后知道报错行，既未确认其为在线可获的不可撤销错误，也未支付解析或运行成本。`min(n, cap)` 只限制 token 计数，未重新运行受 cap 约束的采样或编译。

| 报错类别 | 纳入 / 总量 | 无上限，到行尾 | 256 token，到行尾 | 1024 token，到行尾 |
| --- | ---: | ---: | ---: | ---: |
| 单行模型改写 | 99 / 200 | 2.207× | 1.491× | 1.760× |
| 末段模型改写 | 142 / 144 | 2.169× | 2.087× | 2.137× |
| 定理修改 | 708 / 1,093 | 2.149× | 1.294× | 1.695× |
| Tactic 替换 | 240 / 398 | 2.315× | 1.752× | 1.902× |
| 全部 | 1,189 / 1,835 | 2.161× | 1.394× | 1.729× |

报告值是完整 token 数除以受限 token 数。未限长时合计从 969,397 降到 448,531 个 token。已知错误行行首且未限长时合计 2.241×，其余 cap 汇总和每条记录均写入原始结果。只有末段改写子集在 256 和 1024 cap 均跨过 2×，但该子集来自预先修改的失败证明。即使实际任务与其无偏匹配，按 256 cap 行末计，也至少要让 **96.0%** 的原解码 token 来自这一类可删失败，才能在其他 token 完全不变时把解码 token 减半。真实编译、GPU 和同步成本另计。未纳入条目的可节省量未知，结果仅约束这些条目和两种基于指定诊断行的删尾动作。[逐例结果](results/april-first-error-screen.json) · [运行脚本](code/april_first_error_screen.py)

## 新任务的去留判据

1. 公开动作任务需要先确认正式奖励真实不可撤销。Lean 的 `first`、嵌套 tactic、未闭合语法和修复模式允许后缀改变之前的表面错误。直接回放必须把单独 Lean 执行结果和实际提交语义都固定。AlphaProof 现有 Lean 环境在证明成功或预算耗尽时结束。DeepSeek-Prover-V1.5 的 Truncate-and-Resume 已按首个错误裁剪并复用有效前缀。LeanTree 已在独立子目标上使用状态分解。[AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) · [DeepSeek-Prover-V1.5](https://arxiv.org/abs/2408.08152) · [LeanTree](https://arxiv.org/abs/2507.14722)
2. 固定同一能运行的模型和正式任务，用带同样提前裁剪、状态缓存、连续批处理及合法执行位置的 AR 与最强同模型免草稿 SD 作配对对照。学习质量报 Lean kernel 验证的 pass@预算和最弱域质量。独立的公开强系统给能力坐标，例如 BFS-Prover-V2 报 MiniF2F 95.08% 和 ProofNet 41.4%，不同模型、算力与搜索预算的结果不能直接当作墙钟速度分母。[BFS-Prover-V2](https://arxiv.org/abs/2509.06493)
3. 在新数据上先保持观察任务依赖，令所有可合法消除的工作耗时为零，再估计生成、Lean 核验、通信、反向、等待和剩余同步临界路径的联合余量。只看每项单独的乐观最优无法证明一个配置同时达标。将完全相同的证书和执行位置交给同权限平坦对照。普通工具调用提前执行已有工作，HC/R09 也已审查动作等价和边缘策略梯度，因此实验需要单独识别证书怎样改变真实上传或正式聚合动作，以及它怎样反过来改变下一轮自投机验证成本。[Speculative Actions](https://openreview.net/forum?id=P0GOk5wslg) · [SpecAgent](https://arxiv.org/abs/2610.21463) · [仓库 HC/R09](https://github.com/CK-NOMI/idea/blob/d265130/experiments/HC/R09/record.md)

固定输入用 `60a261c7b50364cf95109216e6c7728f573e7d62` 的 `test/{lme,mlme,thme,tme}_test.jsonl`，tokenizer SHA256 为 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`。以 `tokenizers==0.22.2` 执行 `python -B code/april_first_error_screen.py --april <分片路径> --tokenizer <文件路径> --out <输出文件>`。[官方固定 tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/112d51429c6afaee530e92f97ca2659dbe7cf875/tokenizer.json)
