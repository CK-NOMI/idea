# 复跑 R129

固定训练与数据合同见[规约](protocol.md)，前沿对照见[创新边界](scope.md)。沿用 [R125 的模型镜像核验、原始分片和两个 Python 环境](../R125-math-pilot/reproducibility.md)。固定模型的 MTP 模块经 R125 物证核验，本轮合并导出再次验证 MTP 张量保持原值。正式评估为 AR。

在一个新的运行目录复制 R129 的 `code/`、`data/`、`launch.sh` 后，创建空的 `logs/`、`results/`、`weights/`。默认运行目录的兄弟文件夹 `../hfl-math-pilot-01` 指向 R125 的 GPU 环境与经校验权重。将 `R125_CODE` 和 `R128_CODE` 指向 Git 仓库中对应轮次的 `code/` 目录。

```sh
mkdir -p logs results weights
export PYTHONPATH="$PWD/code:$R128_CODE:$R125_CODE"
../hfl-math-pilot-01/train-env/bin/python -B code/contracts.py
../hfl-math-pilot-01/train-env/bin/python -B code/sft.py --self-test
python3 -B code/evaluate.py --self-test
python3 -B code/analyze.py --self-test

bash launch.sh preflight
bash launch.sh train
bash launch.sh merge
bash launch.sh evaluate
python3 -B code/analyze.py --out results/pilot-analysis.json
```

`launch.sh` 每步创建独立日志、命令、退出码和外层墙钟，拒绝重用已有日志名。预检 v1 的全批投影在交叉熵处显存不足。预检 v2 和正式训练均以 2 例为微批累积四次，对有监督的答案位点计算词表损失。两者的日志分别保存。正式训练序列和转储计时按模型和算力匹配，保存适配器和每步账本。可通过 `bash launch.sh merge` 把 R129 适配器与固定原始分片合并；运行机生成的完整模型分片体积较大，可从原始权重与适配器重建。评估器指纹包含各合并权重的 SHA-256。

[数据复建](data/README.md) · [当前短提示的离线复算](counterfactual-prompt-budget.md) · [训练标签语义的限制](scope.md)
