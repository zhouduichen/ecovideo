# EcoVideo workflow reproduction

The six workflows share a Wan video model backend and committed chunk history. The
first profile uses Krea Realtime 14B and Self-Forcing DMD 1.3B with frozen BF16
weights, four denoising stages and three latent frames per chunk at 832×480.

The runner expects the Krea source at commit
`acf4b7b4e1a3049a0e04782e751d12203334038d`, the two model checkpoints, and the
Wan2.1-T2V-1.3B directory containing UMT5, its tokenizer and the VAE. Install
`requirements.txt` in a CUDA-enabled PyTorch environment. The single-node L40
smoke used `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` with native SDPA.
For frame preparation and quality scoring, install the `torchvision` build
that matches your PyTorch installation, then install `requirements-quality.txt`.

```bash
python -m ecovideo.run \
  --upstream "$KREA_SOURCE" --large "$KREA_WEIGHTS" \
  --small "$SELF_FORCING_WEIGHTS" --wan "$WAN_ASSETS" \
  --workflow bigsmall-fast --chunks 3 --seed 42 \
  --large-device cuda:0 --small-device cuda:1 --aux-device cuda:2 \
  --output runs/bigsmall-fast
```

`--workflow` accepts `small-only`, `large-only`, `bigsmall-fast`, `bigsmall`,
`specwm`, and `latentduet`. Outputs include `chunks.jsonl`, `summary.json`, and
`sample.mp4`. The first chunk includes model loading and prompt encoding.

- BigSmall uses dense, on-demand context replay and supports tuning the change
  threshold with `--bigsmall-threshold`.
- SpecWM runs serially on the common model pair. `--spec-force` exercises a
  specific route, and `--spec-accept` and `--spec-reject` set calibrated thresholds.
  `--spec-overlap` enables one-chunk lookahead. Accept retains the next draft.
  Refine and Reject discard it and rebuild KV from the committed history.
  `small_steps` includes discarded drafts that actually ran. A retained draft
  is counted with the chunk that uses it.
  `--spec-transition-refinement` schedules 3, 2, then 1 denoising steps for chunks
  routed to refinement, starting at the first chunk and at each prompt change.
  Use `--prompt-switch CHUNK PROMPT` to introduce a change during a standalone
  run. The paired baseline used fixed one-step refinement.
- LatentDuet replays both predictor sessions on one host, with a selectable
  residual quantization step and simulated loss via `--duet-drop-chunk`.

`python -m ecovideo.verify_specwm` accepts the same model arguments as `run`.
It compares serial and overlapped committed latents for all three routes and
records the result in `verification.json`. With `--spec-transition-refinement`,
it checks automatic routing and an all-refine run to verify the step schedule.

`python -m ecovideo.duet_stream` uses the same model arguments and adds `--role
cloud` or `--role edge`, `--address`, and `--port`. Run the cloud first, then
start the edge with the same seed, prompt, chunk count, context, and
quantization. To use `--prompt-switch`, pass the same chunk and prompt to both
roles. `--deadline` sets the edge's correction window in seconds.
With shared storage, start both roles together using `--port 0` on the cloud
and `--wait-for-cloud` with the new cloud `stream.jsonl` path on the edge.
The edge loads its model while the cloud prepares its listening endpoint.
Use `--delay-chunk 1=30` and `--duet-drop-chunk 2` on the cloud to exercise late
delivery and loss. The two `stream.jsonl` files record the chosen latent's
history fingerprint per chunk. The cloud replays base small-model fallback,
verifies each commit, and confirms the final history to the edge.
If the cloud is unreachable, the handshake expires, or the TCP connection closes,
the edge finishes the current video locally and records `local_history_complete`.
A successful cloud check is recorded as `shared_history_verified`.

The dual-host check uses one private TCP session and a deadline per request.
The same base 1.3B model serves as edge sampler and cloud replica. The shared
checkpoint profile measures latent commit time. The MP4 is decoded after the
session.

## Verify an existing run

```bash
python -m ecovideo.verify_bigsmall /path/to/paired-run
python -m ecovideo.verify_duet /path/to/stream-run
python -m unittest discover -s tests -v
```

GitHub Actions runs the same regression tests on CPU using test models.
The BigSmall check reads the frozen calibration threshold and verifies each
logged planner allocation, including prompt changes and the skip cap. The
LatentDuet check compares every commitment at both endpoints, confirms the
late-discard and dropped-packet cases, and reads the 45-frame output video.
`--transport-preflight` checks the same protocol using the test-backend logs.

The common profile exercises the three inference workflows. Original-paper
measurements require their corresponding model, cache, and deployment settings.
Archived runs preserve the original deterministic noise schedule. Nearby seed
values can reuse draws at shifted chunk or denoising positions. The paired
quality intervals therefore resample prompts with their seed pairs.

## Paired follow-up

`benchmarks/followup.json` defines the previous SpecWM cases used for warm
timing, the two 12-chunk BigSmall cases, and the clean and faulted TCP trials.
Use the original paired run as `--baseline` and copy its `thresholds.json`
into the new run. `ecovideo.followup` claims a case once across workers and
keeps the fixed and transition-aware timing runs on the same device pair.
`ecovideo.score_followup` reads the new videos and the previous fixed-policy
scores. `ecovideo.report_followup` verifies the budgets, paired settings and
both TCP histories before publishing `followup-results.json`.

The lab launchers use the checkpoints from the original paired experiment and
expect a run under `/data/ecovideo/runs`. Set `RUN` to a fresh run directory and
`BASELINE` to the original paired run. From the repository root, stage the code
and calibration once on shared storage:

```bash
mkdir -p "$RUN"/{workers,source,generation-source,stream/clean,stream/faults}
git archive HEAD | tar -xf - -C "$RUN/source"
git archive HEAD | tar -xf - -C "$RUN/generation-source"
cp "$BASELINE/thresholds.json" "$RUN/thresholds.json"
```

The role accounts need write access to the shared run directories. Launch
`bash "$RUN/generation-source/scripts/launch_followup_generation.sh" "$RUN" "$BASELINE" cloud`
on the host with working NVIDIA management tools, or pass `edge` for the CUDA
driver probe path. Launch
`bash "$RUN/source/scripts/launch_duet_followup.sh" "$RUN" "$BASELINE" ROLE "$CLOUD_ADDRESS"`
on the two hosts with `ROLE` set to `cloud` or `edge`. The stream report counts
correction payload bytes separately from accepted payload bytes.

Case claims persist across worker launches. To retry a failed case, confirm
its owner has exited, move its partial output and status to a backup outside
the run's evaluation directories, then clear its claim before restarting a worker.

## Mechanism ablations

`ecovideo.reproduction` runs a frozen JSON plan with the same model arguments
as `ecovideo.run`, plus `--plan` and `--worker`. Each plan has frozen
`thresholds`, video `cases`, `codec_cases` and a `codec_quantizations` list.
A video case specifies an ID, suite, seed, prompt, chunk count, an ordered
prompt switch schedule or null, and modes. Every comparison in the case uses
the same device pair and execution order rotates across cases. A completed
case becomes visible to other workers after all outputs are written.

- The short prompt suite compares BigSmall Fast's four opening 14B steps with
  the same four steps placed in the last chunk. It also runs both single
  models and full BigSmall. VBench source metadata identifies the sampled
  prompts. CLIP uses the original prompt and generation uses its expansion.
- The two-switch suite compares one-step and transition-aware SpecWM,
  plus serial and overlapped execution with the same transition policy.
  The verifier compares every committed latent and records reused and
  discarded drafts.
- `ecovideo.codec_probe` also runs standalone. Repeat `--quantization` to
  compare multiple steps. Both payloads use the same codec and 14B clean
  conditioning history. The output includes actual coded bytes and latent
  reconstruction errors for each chunk and quantization step.

`ecovideo.score_reproduction` scores published videos using CLIP, MUSIQ and
LPIPS. `ecovideo.report_reproduction --run RUN --plan PLAN` verifies the
complete run and publishes paired timing, quality and codec measurements.
Add `--allow-partial` to see progress and available comparisons. The lab
launch scripts use separate GPU pairs for generation and CPU quality scoring.
