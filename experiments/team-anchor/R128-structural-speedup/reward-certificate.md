# R128｜原 GSM8K 末行评分下，零奖励组能提前停多少？

## 实验对象与判决

这份审计保留 R125 的原始终局评分函数，重放 R127 的两臂真机记录。原评分器允许最后一个独立数字行当最终答案。对任意仍可生成的前缀，若剩余 token 能容纳一条新数字行和另一条新无效行，两种最终奖励都仍可能出现。可以用原 tokenizer 分别补入换行加正确数字和换行加感叹号。还有容量时以原终止 token 结束，恰好填满时由长度上限自然结束。两条候选在无附加语法约束的理想全支持采样下都可达。本轮逐个回放观察到的前缀、按原评分器实际复核两条反例，第一条恒为 1，第二条恒为 0。实际生产浮点下的超小概率、变更后的采样过滤及额外语法都需重新核查。[原评分器](../R125-math-pilot/code/math_data.py) · [R127 观测合同](../R127-live-deadline/protocol.md)

只要还有一个成员的奖励可同时为 0 和 1，一组就可能出现不同奖励，因而普通前缀无法证明整组奖励梯度为零。该否决仅涉及对原目标的路径级确定性提前停止。GRPO 的 KL、熵、衰减或其他全组副作用需按实际实现独立保留。若只要求保持某个估计量的期望，概率续算和梯度重加权属于另一个合同；数值上还要支付方差与额外迭代的成本。

| R127 固定记录 | AR | 原生 MTP1 |
|---|---:|---:|
| 确认两种奖励都可达的观察前缀 | 29,949 | 16,706 |
| 最终四条同奖励的组数 | 29/48 | 26/48 |
| 每题两条证据后缀所需的最大长度范围 | 2–8 token | 2–8 token |
| 全知零组近边界停止的生成时间上界 | 1.0058× | 1.0076× |
| 允许在任一成员首次临近上限即删除同批全部剩余时间的宽松界 | 1.0088× | 1.0301× |
| 可能受近上限条件影响的提交 token 的宽松比例 | 0.608% | 0.606% |

每个允许改变的时点都使用上一个已观测帧的到达时刻，免费给所有候选整个下一帧及最后的前端开销。全知零组界假设知道所有最终奖励，且在所有流都已结束或短到本构造无法证明歧义时可移除全部剩余墙钟。宽松的任一成员界甚至允许这一刻免费消除同批其他所有流的余时，实际的候选无法自动获得这份收益。两项均限定在**原合同及保持到最早干预前的观测执行**，并未运行加速器，不能作为训练端到端加速或所有改进算法的普适上界。换答案提交协议需要与采用新协议的普通 AR、SD 相比，另测质量变化。

## 最接近的公开基线

| 工作 | 结果以及 R128 需要处理的合同差异 |
|---|---|
| GRESO | 用跨轮奖励历史提前跳过低信息题，数学任务报告最高 2.4× rollout 墙钟加速和 2.0× 整体训练加速，准确率保持。普通 prompt 筛选已有这一级强对照。[作者原文](https://arxiv.org/abs/2506.02177) |
| SARA | 根据前几条已完成的回答做 Beta 后验续算决策。相对动态采样单独少 22% rollout，和 DPS 组合报告少 67% rollout 且准确率略高。它报告的是采样次数，采用概率决策并改变组录取。[作者原文](https://arxiv.org/abs/2607.26253) |
| ARC | 闭环流式估计是否继续整组，辅以补位、延期和流水调度。报告 rollout 墙钟减少 37.4%、有效 GRPO 吞吐提高 50.1%、找回 98.9% 原会保留的训练组。用部分观测预测零组已有这个工程先例。[作者原文](https://arxiv.org/abs/2611.29156) |
| Selective Rollout | 在 ALFWorld 用组内部分行动轨迹相似度来提前停止，相对基础流程报告训练墙钟减少 10.7%。零奖励方差路由已有这一直接近邻。[作者原文](https://arxiv.org/abs/2605.05802) |
| TAILROLL / Prism-GRPO / SCRoll | 前者可提前截掉一部分回答，报告长思维链整步节时 21%–22%。Prism 添加执行质量奖励以拆开同成败组，在机器人任务同目标成功率最高减少 56% rollout。SCRoll 用抽样中间奖励改善上游信用分配，训练对象与部分轨迹处理口径应分别比较。[TAILROLL](https://arxiv.org/abs/2611.22206) · [Prism](https://arxiv.org/abs/2608.17423) · [SCRoll](https://aclanthology.org/2026.findings-emnlp.934/) |

既有仓库 R34 给出从完整独立轨迹黑盒精确生成混合组的代价下界，R35 已处理只接受单个固定参考序列时的首错证书，R36 已处理已知正确集合与梯度条件化，R62/R63 已经测试无偏续算及用自投机前缀作条件预测。本轮增加的是**对当前 GSM8K 原评价函数、原始 tokenizer、真实流式轨迹的短后缀否决**。[R34](https://github.com/CK-NOMI/idea/blob/d265130/experiments/team-far/R34/record.md) · [R35](https://github.com/CK-NOMI/idea/blob/d265130/experiments/team-far/R35/record.md) · [R62](https://github.com/CK-NOMI/idea/blob/d265130/experiments/team-far/R62/record.md) · [R63](https://github.com/CK-NOMI/idea/blob/d265130/experiments/team-far/R63/record.md)

## 复跑

用 Python 安装 `tokenizers==0.22.2`。固定原厂 tokenizer 的 SHA256 为 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`。[原厂固定 tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/112d51429c6afaee530e92f97ca2659dbe7cf875/tokenizer.json)

```sh
python -B code/reward_certificate_audit.py \
  --r127 ../R127-live-deadline --grade ../R125-math-pilot/code/math_data.py \
  --tokenizer /tmp/tokenizer.json --out /tmp/r128-reward-certificate.json
```

[实现](code/reward_certificate_audit.py) · [逐题原始审计](results/reward-certificate-audit.json)
