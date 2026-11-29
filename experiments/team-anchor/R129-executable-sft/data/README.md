# R129 数据与 CPU 自测

数据源为 GSM8K 固定修订 `3101c7d5072418e28b9008a6636bde82a006892c`。构建程序核验官方训练及测试文件的 SHA-256。测试样本只向解码接口提供题目和由题目确定的操作数表。数字 gold 由评分器读取。[GSM8K 源数据与许可](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) · [原厂 Qwen tokenizer 和 chat 模板](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/112d51429c6afaee530e92f97ca2659dbe7cf875)

- `train.jsonl` 保留 7,473 道固定训练题。三种格式共享题号和真值。4,848 道题有两种可执行标签，另外 2,625 道使用同一自然语言标签。执行校验核对算术、操作数引用和最后数值。
- `test.jsonl` 固定每个长度区 32 道，共 128 道。它避开 R125–R128 归档出现的 104 道官方测试题，也检查与训练题的无视大小写、空白和 Unicode 正规化的完整题文匹配。
- `test-confirm.jsonl` 存放剩余 1,087 道符合条件的官方测试题，与小样本分开。原始测试题是否曾进入基础模型的预训练无法从这些文件判断。
- `data-audit.json` 记录输入、输出哈希、试题顺序、分区数、回退原因和纯文本 token 账本。

实际训练使用 chat 模板、动作说明、操作数表和 EOS。按固定的 1,024 道 SFT 题和批次顺序，普通文本、常规程序和紧凑指令的未填充总 token 分别为 191,461、330,982 和 300,963。正式 SFT 每个优化步骤含四个微批，各自按 2 条填充。相应账本为 222,702、364,908 和 335,836。早期 CPU 文件的 284,376、437,272 和 412,536 是假设 8 条一起填充的反事实计数。CPU 自测还核验了 22,419 份参考目标和 3,645 个留出题提示的输入隔离。[CPU 自测原始结果](../results/data-cpu-check.json) · [两种填充口径的原始结果](../results/prompt-budget.json)

从 R129 根目录复跑。若各轮目录不在同一父目录，给构建命令显式传入 `--r125`、`--r126`、`--r127`、`--r128` 路径。`QWEN_TOKENIZER` 指向包含官方 `tokenizer.json`、`tokenizer_config.json` 和 `chat_template.jinja` 的目录。检验脚本通过 `PYTHONPATH` 访问前两轮复用的 Python 模块。

```sh
python -B code/build_data.py --tokenizer "$QWEN_TOKENIZER/tokenizer.json" --out /tmp/r129-rebuild
PYTHONPATH="code:$R125_CODE:$R128_CODE" python -B code/verify_data.py \
  --data /tmp/r129-rebuild --model-tokenizer "$QWEN_TOKENIZER" --out /tmp/r129-cpu.json
```
