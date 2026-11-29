# 单卡数学后训练 Pilot 复跑记录

本文说明如何从保存的实验输入在另一个目录重跑。每次运行的实际配置、退出状态、原始回答及诊断以 `logs/` 和 `results/` 为准。下文的完整矩阵是复跑命令，完成情况逐臂读取退出码和校验结果。

## 固定输入与环境

| 输入 | 标识与核查方式 |
|---|---|
| 研究起点 | `CK-NOMI/idea` 的 `c2ec9457b4667d3c706f3d6ab2902195373ff33d`。新实验使用本目录相应发布提交；记录 `git rev-parse HEAD`。 |
| 模型 | `Qwen/Qwen3.5-0.8B` 上游 `112d51429c6afaee530e92f97ca2659dbe7cf875`。12 个文件的长度、Git blob SHA-1 或大对象 SHA-256 见 `environment/model-manifest.json`。唯一权重分片 1,746,942,600 字节，SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。 |
| 数据 | GSM8K 官方 `3101c7d5072418e28b9008a6636bde82a006892c`。`data/data.meta.json` 保存官方两个原始文件 SHA-256。主清单 `data/data.jsonl` 为 `b63221aacba53119009973a0a1db164e4004fc960e3129b547929bae860f3433`；含全部主清单及 4 道新训练题的 `data/continuation.jsonl` 为 `918e2f067d47b7f084ede3a2c1c0bc196967108f80a5f180e430ba2e7d0583cf`。 |
| 正式权重快照 | `results/training/snapshots.pt` 保存各正式版本的全部可训练参数。实测文件 SHA-256 `d9430de38aad2b0be62166ec45e3ae21ddcbb3d46d9ff8672401c2cb736a433b`。固定模型的其余参数从上游分片载入。跨 PyTorch 版本另作张量逐位核对。 |
| 训练环境 | Linux x86_64、Python 3.11.10、RTX 3090 24 GB、驱动 580.119.02、PyTorch 2.5.1+cu124、Transformers 5.3.0、safetensors 0.8.0。训练进程复用系统 PyTorch；该机器使用库内 PyTorch 实现运行 Qwen 门控层。 |
| 解码环境 | 同卡的独立 Python 3.11.10 环境。预检运行时记录 vLLM 0.17.1、PyTorch 2.10.0+cu128、Transformers 4.57.6、BF16。两个环境的已安装版本分别在 `environment/train-observed-packages.txt` 和 `environment/vllm-observed-packages.txt`。两个环境的 `pip check` 均通过。版本清单用于核对与约束解析；未保存原系统镜像或全部安装包的字节指纹。 |

[模型固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/112d51429c6afaee530e92f97ca2659dbe7cf875) · [GSM8K 固定版本](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) · [研究起点 README](https://github.com/CK-NOMI/idea/blob/c2ec9457b4667d3c706f3d6ab2902195373ff33d/README.md)

在 Linux 训练机进入本实验发布目录，创建新的运行根目录。此后的命令假设同一 Bash 会话，以及 `/opt/conda/bin/python` 已与训练环境所列系统 PyTorch 匹配。包镜像可由 `pip` 的 `--index-url` 配置。

```bash
set -euo pipefail
study_dir=$PWD
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/hfl-math-repeat-XXXXXXXX")
cp -R "$study_dir/code" "$study_dir/environment" "$study_dir/data" "$run_dir/"
cd "$run_dir"
mkdir logs results
/opt/conda/bin/python -m venv --system-site-packages train-env
/opt/conda/bin/python -m venv vllm-env
train-env/bin/python -m pip install -c environment/train-observed-packages.txt transformers==5.3.0 safetensors==0.8.0
vllm-env/bin/python -m pip install -c environment/vllm-observed-packages.txt vllm==0.17.1
train-env/bin/python -m pip check
vllm-env/bin/python -m pip check
```

### 模型与数据准备

`get_model.py` 优先从 ModelScope 获取每个文件，在临时文件核对大小和固定摘要后才发布。镜像传输失败或摘要不符时，20 MiB 以内的非权重文件支持 `--upstream-small-dir` 指定的缓存，并可尝试上游固定版本。能联网的工作站可从上方固定模型版本取元数据，传到服务器的这个目录。已有损坏文件会指名报错并保留，可把原件归档再重试。权重分片始终需要清单里的完整 SHA-256。首次旧下载器失败及人工补齐过程保留在 `model-download*.log`；修订下载器另一次真实对照见 `logs/model-fetch-recovery-replay.jsonl`，当次镜像 `LICENSE` 长度及 `README.md` 摘要不符，两者从本地固定版本恢复。另两个受检小文件在这次复跑中直接通过镜像验证。

```bash
python3 environment/get_model.py --self-test
# 若服务器有已传入的上游小文件，在下一行附加 --upstream-small-dir /path/to/metadata
python3 -u environment/get_model.py --out models/qwen | tee logs/model-download-new.jsonl
python3 environment/get_model.py --verify-only --out models/qwen
sha256sum data/data.jsonl data/continuation.jsonl
```

如果模型目录已保存，也可在全新运行目录把它链接为 `models/qwen`，直接执行 `--verify-only`。已入库的两份数据清单可直接训练。若要从原始官方文件重建，可以联网执行下列命令；已保存的官方 `train.jsonl`、`test.jsonl` 可用两个脚本的 `--source-dir` 指定，均会核对固定源摘要。

```bash
mkdir regenerated
python3 code/math_data.py --out regenerated/data.jsonl
python3 code/continuation.py --prepare-data --primary-data regenerated/data.jsonl --out regenerated/continuation.jsonl
cmp data/data.jsonl regenerated/data.jsonl
cmp data/continuation.jsonl regenerated/continuation.jsonl
```

### CPU 自检、GPU 预检与固定训练前缀

```bash
python3 code/math_data.py --self-test
train-env/bin/python code/train_pilot.py --self-test
python3 code/continuation.py --self-test
python3 code/score_pilot.py --self-test
python3 code/stage_compare.py --self-test
vllm-env/bin/python code/bench.py --self-test
train-env/bin/python code/loopback_aggregate.py > logs/loopback-cpu.json
python3 code/bench_weights.py models/qwen --out results/weight_audit.json
train-env/bin/python environment/gpu_preflight.py models/qwen > results/gpu-preflight.json
train-env/bin/python -u code/train_pilot.py --model models/qwen --data data/data.jsonl --out results/training > logs/training-1.log 2>&1
python3 code/audit_training.py --data data/data.jsonl --training results/training --out results/training-audit.json
train-env/bin/python code/score_pilot.py --audit-snapshots results/training/snapshots.pt --out results/delegated-flat-replay.json
train-env/bin/python code/quantization_check.py --snapshots results/training/snapshots.pt --out results/candidate_quantization.json
```

`bench_weights.py` 在配置、索引、分片头和完整分片摘要之间交叉认证一层 MTP 及 15 个张量；GPU 预检再验证 BF16 乘法与 tensor 样本。是否真的启用起草器要查看具体引擎输出中的 `num_drafts`、`num_draft_tokens`、`num_accepted_tokens`。原始基础模型的 MTP1 短预检有 17 个提议、15 个接受。原始 Lookup2 短预检有 `num_decodes: 3, num_spec_decodes: 1` 的混合批次断言失败。预检的数据与正式组的测量分开。

普通 HFL 使用每端两题、每题 4 答，训练随机起点 61903；四端分成两个各含两端的区域。第二个本地更新从各自第一个区域模型重新生成。每个组仅训练正式模型末端 RMSNorm 的 1,024 个系数，共做一次组内标准化奖励的策略梯度步，学习率 0.003，每个本地更新重建 FP32 Adam 并舍入 BF16。所有同奖分组留下原始生成且不更新。训练过程没有 PPO 裁剪、KL 正则和独立训练草稿模型。

`ordinary_flat` 是每端连续做两次本地更新后云平均的 FedAvg。第一次实际更新与 HFL 共用；第二次从各自第一次本地权重真实重采样，相同题目、计算和 RNG 种子。保存的第 2 波四题 × 四答逐 token 相同，最终正式参数相距 L2 0.00884315。`flat` 是另一个对照，给平坦系统同样层内委托、驻留、同步点与归约顺序。`delegated-flat-replay.json` 在已实现的本地更新上验证四次区域规约、三个云候选都逐位相等。这个重放直接验证参数映射，独立网络、下一轮轨迹与真实系统墙钟由各自的部署实验检验。

同一张 GPU 串行执行 HFL 前缀共 60.896244 秒，普通 flat 重用第一波的分支口径为 60.812657 秒。HFL 八组的生成共 57.952069 秒，奖励解析 0.007932 秒，梯度前向重放 2.712144 秒，反向 0.051877 秒，优化 0.084235 秒。两波最慢客户端分别为第 3 端 8.857111 秒和第 2 端 8.904975 秒。8 组中 3 组有奖励差异，共 5/32 个答案正确，15/32 因 160 token 上限截断。两条分支的共有部分在同一部署成本中只计一次。`stage_seconds` 含构造三个候选与平坦一致性诊断，具体 Oracle 账本应核对所称共有时间，例如最后一个共同客户端完成的时间戳是 60.881245 秒。

### 独立校准、冻结选择与未见题

`run_engine.sh` 的每个 ID 写入独立路径，拒绝复用输出。它从本轮 `results/training/snapshots.pt` 与 `results/weight_audit.json` 读入参数，保存 `.command`、`.log`、`.exit`。`--profile` 在正式计时样本以外另跑带埋点的组。以下示例复现预先声明的五种解码配置和三个正式云候选。若独立运行失败，保存失败退出码、配置和日志，再完成其他可运行臂。每个失败复诊发新 ID，在评分时只选同配置的单份数据。各阶段的原始 `.command` 给出该臂实际使用的全部参数。

```bash
versions=cloud,minus,plus
for arm in ar lookup2 mtp1; do
  if ! bash environment/run_engine.sh "smoke/$arm" "$arm" base cal 1 greedy --max-new 32 --limit 1 --eager; then
    printf 'Retained short preflight failure for %s\n' "$arm" >&2
  fi
done
```

初始 Lookup2 的 mixed decode 断言需要加载随仓库保存的 vLLM 0.17.1 补丁。`environment/vllm-0171-gdn.json` 记录来源、上游合并提交以及两个原始和修改后文件的摘要。补丁调整零草稿解码行的循环状态索引。只有独立预检、真实起草计数与逐 token 对照能检验这条路径。相同补丁、相同硬件配置上的 AR/Lookup/MTP 应另存运行，不混合原始或不同补丁的计时。首次带补丁的 Lookup2 短预检保存于 `results/preflight-fixed/lookup2`，单题共有 22 个推测块、44 个起草 token、14 个接受。完整矩阵能否通过正式合同，检查各自校准与测试原始结果。[上游修复记录](https://github.com/vllm-project/vllm/pull/56531)

在刚创建的 vLLM 环境中执行一次以下步骤。在同一补丁下按实际 `.command` 的 eager/编译配置、长度、重复数及组采样方式复跑；若原始研究保留了不同设置，使用不同目录并分别报告。原始五臂尝试中早期 AR 等条件可在日志中查到，不能由示例的推荐比较设置替代。

```bash
site_dir=$(vllm-env/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
patch_record=environment/vllm-0171-gdn.json
patch_file=$PWD/environment/vllm-0171-gdn.patch
python3 - "$site_dir" "$patch_record" "$patch_file" <<'CHECK'
import hashlib, json, pathlib, sys
site,record,patch = map(pathlib.Path,sys.argv[1:])
meta=json.loads(record.read_text())
assert hashlib.sha256(patch.read_bytes()).hexdigest()==meta['patch_sha256']
for name, values in meta['files'].items():
    assert hashlib.sha256((site/name).read_bytes()).hexdigest()==values['original_sha256'], name
CHECK
(cd "$site_dir" && patch -p1 < "$patch_file")
python3 - "$site_dir" "$patch_record" <<'CHECK'
import hashlib, json, pathlib, sys
site,record=map(pathlib.Path,sys.argv[1:])
for name, values in json.loads(record.read_text())['files'].items():
    assert hashlib.sha256((site/name).read_bytes()).hexdigest()==values['applied_sha256'], name
CHECK
for arm in ar lookup2 mtp1; do
  if ! bash environment/run_engine.sh "smoke-patched/$arm" "$arm" base cal 1 greedy,sample --limit 1 --max-new 32; then
    printf 'Retained patched short preflight failure for %s\n' "$arm" >&2
  fi
done
for arm in ar lookup2 lookup4 mtp1 mtp2; do
  if ! bash environment/run_engine.sh "cal-fixed/$arm" "$arm" "$versions" cal 3 greedy,sample --profile; then
    printf 'Retained calibration failure for %s\n' "$arm" >&2
  fi
done
# 如果 MTP2 使用 --resume-from 完成，改成最后一次有效目录。归档运行使用 cal-resume-5/mtp2。
mtp2_cal_source=${mtp2_cal_source:-results/cal-fixed/mtp2}
python3 code/assemble_grid.py --out results/cal-grid results/cal-fixed/{ar,lookup2,lookup4,mtp1} "$mtp2_cal_source"
train-env/bin/python code/score_pilot.py --runs results/cal-grid --data data/data.jsonl \
  --decision-snapshots results/training/snapshots.pt --screen-cal-arms --out results/cal_lock.json
for arm in ar lookup2 lookup4 mtp1 mtp2; do
  if ! bash environment/run_engine.sh "test-fixed/$arm" "$arm" "$versions" test 3 greedy,sample --profile; then
    printf 'Retained held-out failure for %s\n' "$arm" >&2
  fi
done
train-env/bin/python code/score_pilot.py --runs results/test-fixed --data data/data.jsonl \
  --decision-snapshots results/training/snapshots.pt --lock results/cal_lock.json --out results/heldout.json
```

已归档的校准选择实际取自 `results/cal-grid/sources.json` 列出的原始文件，AR/Lookup2/Lookup4/MTP1 使用 `cal-fixed`，MTP2 使用 `cal-resume-5/mtp2`。MTP2 历次中断、非法显存访问及重试的退出码均保留。每次恢复取上一轮 `bench_runs.jsonl` 中已完整落盘的相同组，不叠加早先重复观察；命令例如在新的运行 ID 末尾加 `--resume-from results/cal-resume-4/mtp2/bench_runs.jsonl`。仅当资源配置、权重、数据、采样与计时语义经过核对时，才可允许 Oracle 的 `--equivalent-bench-sources` 接受两种仪器脚本指纹。已有的校准锁 SHA-256 是 `952244163921165131e5f5a5ac7482bbcbac5e525925be114df27baeb8a78c07`，新的独立 GPU 复跑会有自己的计时、锁与校验和。

Lookup2/4 以相同 prompt 的后缀匹配 2–8 个 token，分别起草最多 2/4 个；MTP1/2 共享模型的原生模块。按校准选择合格方法；测试集禁止重新筛臂。评分器要求每个相同正式版本上的贪心 token 与 AR 一致、采样组完整、预算与输入匹配、SD 活动计数有效、总体和两个区域经验质量均满足各自选择条件。`--screen-cal-arms` 保存每个未通过臂的原因；剩余菜单上的 Oracle 只覆盖剩余菜单。`code/optimistic_oracle.py` 另做原始计时表的放宽比较，可保留未通过质量或一致性的完整时长；缺失的格点及其时间假设须读输出，禁止把有限子集封为全库上界。用于同预算可行基准时要带校准锁中 `reference` 的实际版本和方法，不能用一个未锁定的弱分母代替。

下面的 Oracle 命令独立读取原始测试计时，可在严格评分因贪心不一致等原因失败后运行。若 `reference` 的题组计时本身不完整，应按脚本的校验报错记录缺失。可证实共享临界耗时及基准其余必需计时后，再用新的输出名添加 `--ledger`。

```bash
reference=$(python3 -c 'import json; print("/".join(json.load(open("results/cal_lock.json"))["selection"]["reference"]))')
python3 code/optimistic_oracle.py --runs results/test-fixed --data data/data.jsonl \
  --split test --reference "$reference" --out results/heldout-optimistic.json
```

阶段配对控制使用同一固定补丁和编译配置。程序让 `client0,…,client3` 和 `edge0,edge1` 只跑本域，云、普通 flat、同委托 flat 和起点则跑全部相同题。归档实测中没有 SD 通过校准；按补记，阶段仅使用校准上最快活动的 MTP1 作诊断。该诊断不会重开正式模型的选择。

```bash
bash environment/run_locked_grid.sh controls stage-controls ar,mtp1
python3 code/stage_compare.py --roots results/stage-controls --data data/data.jsonl \
  --split test --stages client,edge,cloud,ordinary_flat,flat,base --arms ar,mtp1 --out results/matched-stage-analysis.json
```


### 验证反馈部署、通信与经济指标

`cal_lock.json` 记录普通参考 `reference`、计时选择 `feedback_choice`、真正读实收计数的 `verifier_choice`、阻断计数的 `verifier_feedback_off`、固定已部署引擎的阻断对照 `verifier_feedback_off_same_deployed_engine`。`technical_ar_control` 为事前指定的 `cloud/ar` 技术对照，结果标注 `technical_control_only`，正式反馈变化字段为 `null`。只在锁给出合格版本/引擎时部署，若不同规则落到同一版本与引擎，则记录参数同一性。下列命令以真正读计数的选择为例。每一次执行使用新的输出目录。有同样版本和引擎的多项选择可以引用同一份原始生成作为共同前缀，必须明确记录重用。

```bash
choice=verifier_choice
pair=$(python3 -c 'import json,sys; x=json.load(open("results/cal_lock.json"))["selection"][sys.argv[1]]; assert isinstance(x,list) and len(x)==2; print(*x)' "$choice")
read -r version decoder <<< "$pair"
bash environment/run_engine.sh "next/$choice" "$decoder" "$version" next_train 1 sample
train-env/bin/python code/continuation.py --model models/qwen --primary-data data/data.jsonl \
  --data data/continuation.jsonl --training results/training --lock results/cal_lock.json \
  --choice "$choice" --bench "results/next/$choice" --out "results/continuation-$choice"
```

完成后可从校准原始计数验证同委托平坦系统的选择与正式参数，并用这四个客户端的下一次实际回传独立归约。仅验证已存在的分支；若还没有下一轮产物，去掉 `--continuation` 仅汇报校准决定。

```bash
train-env/bin/python code/delegated_decision_replay.py --self-test
train-env/bin/python code/delegated_decision_replay.py --runs results/cal-grid --data data/data.jsonl \
  --lock results/cal_lock.json --snapshots results/training/snapshots.pt \
  --continuation "results/continuation-$choice" --out results/delegated-decision-and-next.json
```

实际归档的选择为 `technical_ar_control`。4 个新组在 `results/continued/cloud-ar` 生成，参数重放和回传在 `results/continued/ar-replay`，CPU 独立复核见 `results/delegated-decision-and-next.json`。该锁下技术分支恰好落在与验证规则回退相同的 `cloud/ar`，4 个组的组内奖励方差均为零。完整路径确实执行了重放、传输、归约、写入，六条应用消息双端摘要以及最终云张量逐位吻合，下一正式云权重的 L2 变化为 0。每组所用 GPU、轨迹和回环是共享的，独立重算参数能验证形式等价，无法提供两次独立联网部署的速度比。

新训练组是 GSM8K 官方训练集中每端另一个固定问题，共 4 题 × 4 答。`continuation.py` 检查锁、快照、数据哈希、prompt token、组大小、EOS 与奖分，再安装所选正式参数、使用 vLLM 已生成的动作在 HF 做梯度前向重放和反向。这个训练/服务组合有独立运行时；若保留了 behavior logprobs，可审计被采样 token 上的 HF 差值。过程没有离策略校正，也不凭有限轨迹证明两个内核有相同组联合分布。

训练前缀记录每条逻辑消息 2,048 字节和实际主机/设备拷贝。所报逻辑参数量，HFL 的 8 条端上传、8 条端下载、各 2 条区域上下行共 40,960 字节；普通 flat 的各 4 条上下行共 16,384 字节。比较预算时应区分共同可用上限与实际使用量，另计参与反馈决策的信息和下发代价。前缀的物理跨区通信及同步等待记录为 `null`。下一轮 `loopback.json` 接收真实的 4 条端→边缘、2 条边缘→云 BF16 参数消息，并用接收张量完成正式归约，单向应用负载合计 12,288 字节。接收数不是第二份上行负载。`full_phase_with_setup_and_join_s` 是该阶段临界耗时，发送、接收、wait 和并发线程跨度彼此重叠。回环阶段不含向下分发及 TCP/IP 链路字节；CPU 合成回环日志与真正执行某训练分支才写出的回环日志应分开。真实跨地域 RTT、丢包、并发等候目前只能在相应物理实验另测。

报告中给出逐组生成、可获得的起草/目标前向/采样事件、拒绝及接受计数、无法单独分离的验证/回退耗时、反向、通信、等待和长尾。缺测值保留 `null`，CPU 与 GPU 计时或嵌套事件不能相加。每次部署实际发生的冷启、切换、校准/反馈探测、回传与新组训练都要计费。`continuation.py --decision-seconds` 只接受有实际证据的选择费用；未提供则完整成本保持缺测。`score_pilot.py --ledger` 仅接受同一串行周期、注明账目来源且已排除重叠的共享临界成本，生命周期时间到质量仍需独立训练曲线。

冻结候选与题组的事后择优是有限表上的经验上界。题内多个答案、计时重复和客户端都不能冒充独立训练种子。质量受限的真实部署、可重现全部收益的公平 flat、是否达到 15%、是否进入第二规模或多训练种子的决定，以及 G1–G7 的实证等级，以本实验结果记录为准。

## 用归档结果直接重算最终表

每个网格的 sources.json 列出唯一采用的原始运行。留出 MTP2 使用 test-fixed-recovery-10/mtp2。十次恢复保留了真实成功的题组和原始失败记录。网格中每个题组只计一次。对于需要确认来源的不同 bench.py 哈希，归档中原函数 generate 的抽样和计时未改变，恢复版只从相同配置与数据指纹的上次档案读取事先完成的行，并在重启后重新热身。各进程实际费用另见 cal-engine-attempts.json 及 test-engine-attempts.json。

在新建结果目录复算核心表可以沿用归档锁。

```bash
out=$(mktemp -d)
python3 -B code/optimistic_oracle.py --runs results/test-grid --data data/data.jsonl --split test --reference cloud/ar --ledger results/ledger.json --out "$out/oracle.json"
python3 -B code/audit_decisions.py --runs results/test-grid --data data/data.jsonl --lock results/cal_lock.json --out "$out/decisions.json"
python3 -B code/oracle_intervals.py --runs results/test-grid --data data/data.jsonl --lock results/cal_lock.json --ledger results/ledger.json --out "$out/intervals.json"
python3 -B code/identical_model_control.py --runs results/stage-controls --out "$out/identical.json"
```

留出正式网格的全部五臂使用相同的 bench.py 来源版本。在归档校准网格中四臂用修复前的记录脚本，MTP2 使用增加断点功能的记录脚本。复算其宽松 Oracle 时，核对原函数及两份指纹后按 `--equivalent-bench-sources` 传入 results/cal-grid/sources.json 中的两份哈希。重画图使用可选 Matplotlib 3.9.4，运行 `python3 code/plot_pilot.py --oracle "$out/oracle.json" --out "$out/figure"`。
