# EcoVideo 工作流复现

六种运行模式共用 Wan 视频模型后端，以及由各片段已提交的潜变量组成的历史。首个实验配置使用 Krea Realtime 14B 和 Self-Forcing DMD 1.3B，冻结 BF16 权重，采用四步去噪。每个片段包含 3 个潜空间帧，输出分辨率为 832×480。

运行前准备 Krea 源码（提交 `acf4b7b4e1a3049a0e04782e751d12203334038d`）、两个模型检查点，以及包含 UMT5、对应分词器和 VAE 的 Wan2.1-T2V-1.3B 目录。在支持 CUDA 的 PyTorch 环境中安装 `requirements.txt`。单节点 L40 冒烟测试使用 `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` 和原生 SDPA。抽帧和画质评分还需要与 PyTorch 版本匹配的 `torchvision`，随后安装 `requirements-quality.txt`。

```bash
python -m ecovideo.run \
  --upstream "$KREA_SOURCE" --large "$KREA_WEIGHTS" \
  --small "$SELF_FORCING_WEIGHTS" --wan "$WAN_ASSETS" \
  --workflow bigsmall-fast --chunks 3 --seed 42 \
  --large-device cuda:0 --small-device cuda:1 --aux-device cuda:2 \
  --output runs/bigsmall-fast
```

`--workflow` 支持 `small-only`、`large-only`、`bigsmall-fast`、`bigsmall`、`specwm` 和 `latentduet`。输出包括 `chunks.jsonl`、`summary.json` 和 `sample.mp4`。首个片段的耗时包含模型加载和提示词编码。

- **BigSmall** 按需回放稠密上下文，可用 `--bigsmall-threshold` 调整变化阈值。
- **SpecWM** 默认在共用的大小模型上串行执行。`--spec-force` 可指定路由，`--spec-accept` 和 `--spec-reject` 用于设置校准阈值。`--spec-overlap` 启用一个片段的预生成。走 Accept 路由时保留下一片段的草稿，走 Refine 或 Reject 路由时丢弃该草稿，并用已提交的历史重建 KV 缓存。`small_steps` 包含实际执行后被丢弃的草稿步数，保留的草稿计入使用它的片段。`--spec-transition-refinement` 在首个片段和每次提示词切换后，按片段位置为进入 Refine 路由的片段安排 3、2、1 步去噪，之后继续使用 1 步。独立运行时可通过 `--prompt-switch CHUNK PROMPT` 切换提示词，`CHUNK` 从 0 开始计数。配对基线采用固定的单步修正。
- **LatentDuet** 在同一主机上回放两个预测会话。可用 `--duet-quantization` 设置残差量化步长，用 `--duet-drop-chunk` 模拟丢包。

### 验证 SpecWM 的串行与并行执行

`python -m ecovideo.verify_specwm` 接收与 `ecovideo.run` 相同的模型参数。验证器默认分别比较 Accept、Refine 和 Reject 路由下串行与并行执行时提交的潜变量，并将结果写入 `--output` 指定目录中的 `verification.json`。使用 `--spec-transition-refinement` 时，验证自动路由和全程 Refine 两种运行的去噪步数安排。通过 `--spec-force` 可以只验证指定路由。

### 运行 LatentDuet 的 TCP 双端实验

`python -m ecovideo.duet_stream` 接收相同的模型参数，另有 `--role cloud` 或 `--role edge`、`--address` 和 `--port`。通常先启动云端，再启动边缘端。两端传入相同的种子、提示词、片段数、上下文长度和量化步长。若使用 `--prompt-switch`，两端传入相同的片段索引和提示词。`--deadline` 指定边缘端等待每个片段修正的时限，单位为秒。

使用共享存储时可以同时启动两端。云端传入 `--port 0`，边缘端通过 `--wait-for-cloud` 指向本次云端运行生成的 `stream.jsonl`。云端准备监听地址时，边缘端可同时加载模型。云端传入 `--delay-chunk 1=30` 和 `--duet-drop-chunk 2` 可测试延迟交付和丢包。

两端分别在 `stream.jsonl` 记录每个片段选定潜变量后的历史指纹。云端会重放小模型回退路径，验证每次提交，并向边缘端确认最终历史。遇到云端不可达、握手超时或 TCP 连接断开时，边缘端继续在本地生成完当前视频，记录 `local_history_complete`。云端成功核验后，边缘端记录 `shared_history_verified`。

双主机检查使用一个私有 TCP 会话，每次请求有独立的截止时间。边缘端采样和云端重放共用同一个 1.3B 基础模型检查点。这组配置测量潜变量提交耗时，会话结束后再解码并生成 MP4。

## 验证已有运行

```bash
python -m ecovideo.verify_bigsmall /path/to/paired-run
python -m ecovideo.verify_duet /path/to/stream-run
python -m unittest discover -s tests -v
```

GitHub Actions 使用测试模型在 CPU 上执行同一组回归测试。

- `verify_bigsmall` 接收配对实验根目录，从 `thresholds.json` 读取固定的校准阈值，逐片段检查日志中的规划器步数分配，包括提示词切换和连续跳过上限。
- `verify_duet` 接收 TCP 实验根目录，比较 `duet-edge/stream.jsonl` 和 `duet-cloud/stream.jsonl` 中两端的每次提交，检查延迟修正是否被丢弃、模拟丢包是否生效，并读取 `duet-edge/sample.mp4` 验证 45 帧输出。加上 `--transport-preflight` 后，验证器改用 `workers/tcp-preflight-edge.log` 和 `workers/tcp-preflight-cloud.log` 中的测试后端日志检查同一协议。

共用配置覆盖 BigSmall、SpecWM 和 LatentDuet 三种推理方法。复现原论文的测量结果需要各论文对应的模型、缓存配置和部署条件。归档运行沿用原有的确定性噪声调度，相近的种子可能在错开的片段或去噪步重用相同的噪声抽样。因此，画质配对区间按提示词及其种子对进行重采样。

## 配对后续实验

`benchmarks/followup.json` 定义了用于热启动计时的既有 SpecWM 案例、两个 12 片段的 BigSmall 案例，以及正常和注入故障的 TCP 实验。将原配对运行作为 `--baseline`，并把它的 `thresholds.json` 复制到新运行目录。

`ecovideo.followup` 在多个 worker 之间只认领每个案例一次，在同一设备对上运行固定策略和提示词切换感知策略的计时实验。`ecovideo.score_followup` 读取新生成的视频和原先的固定策略评分。`ecovideo.report_followup` 验证步数预算、配对设置和两个 TCP 实验的提交历史，再写出 `followup-results.json`。

实验室启动脚本使用原配对实验的检查点，运行目录应位于 `/data/ecovideo/runs` 下。令 `RUN` 指向新的运行目录，`BASELINE` 指向原配对运行。在仓库根目录运行以下命令，把代码和校准阈值放到共享存储。

```bash
mkdir -p "$RUN"/{workers,source,generation-source,stream/clean,stream/faults}
git archive HEAD | tar -xf - -C "$RUN/source"
git archive HEAD | tar -xf - -C "$RUN/generation-source"
cp "$BASELINE/thresholds.json" "$RUN/thresholds.json"
```

两端运行账户均需有共享运行目录的写权限。在 NVIDIA 管理工具可用的主机上执行 `bash "$RUN/generation-source/scripts/launch_followup_generation.sh" "$RUN" "$BASELINE" cloud`。使用 CUDA 驱动探测的主机将最后一个参数改为 `edge`。在两台主机上分别执行 `bash "$RUN/source/scripts/launch_duet_followup.sh" "$RUN" "$BASELINE" ROLE "$CLOUD_ADDRESS"`，将 `ROLE` 设为各自的 `cloud` 或 `edge`。流式报告分别统计发出的修正载荷字节数和边缘端接受的载荷字节数。

后续实验的案例认领使用符号链接，重启 worker 后仍会保留。重试失败案例时，先确认原 worker 已退出，再将部分输出和状态文件移到评测目录之外备份，最后清除该案例的认领链接并重启 worker。

## 机制消融实验

`ecovideo.reproduction` 按固定的 JSON 计划运行。模型参数与 `ecovideo.run` 相同，另需传入 `--plan` 和 `--worker`。计划包含固定的 `thresholds`、视频 `cases`、`codec_cases` 和 `codec_quantizations` 列表。视频案例指定 ID、实验组、种子、提示词、片段数、按片段索引排序的提示词切换列表（也可为 `null`）及运行模式。上下文长度依次采用案例的 `context_frames`、计划级 `context_frames`、命令行的 `--context-frames`。

同一案例的各个对照版本使用同一设备对，执行顺序在不同案例之间轮换。worker 在写完所有输出后发布完整案例。多个 worker 通过文件锁认领案例。发现还有案例正在运行时，其他 worker 会等待。进程退出时锁自动释放，未完成的案例可以重新认领。跨主机并行时，将运行目录放在支持跨主机文件锁的共享存储上，并为各 worker 配置共享写权限。

- 短提示词实验比较 BigSmall Fast 在开头执行的 4 步 14B 去噪，以及把同样 4 步放在最后一个片段执行的版本。同时运行两个单模型模式和完整 BigSmall。VBench 来源元数据标识抽样的提示词。CLIP 评分使用原始提示词，视频生成使用扩写后的提示词。
- 两次提示词切换实验比较固定单步与切换感知的 SpecWM 修正策略，并在相同切换策略下比较串行和并行执行。验证器逐一比较已提交的潜变量，记录重用和丢弃的草稿。
- `ecovideo.codec_probe` 支持独立运行。重复传入 `--quantization` 可比较多个量化步长。残差与完整潜变量使用同一编解码器，并共享由 14B 干净潜变量组成的条件历史。输出包括每个片段在各量化步长下的实际编码字节数及潜变量重建误差。

`ecovideo.score_reproduction` 使用 CLIP、MUSIQ 和 LPIPS 为已发布的视频评分。`ecovideo.report_reproduction --run RUN --plan PLAN` 校验完整运行并发布配对计时、画质和编解码测量结果。加上 `--allow-partial` 可查看进度和已有结果支持的对照。实验室脚本将 GPU 视频生成和 CPU 画质评分分开执行。
