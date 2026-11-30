# Changelog

All notable changes to ezexl3 are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`--strip-vision` / `--strip-mtp`: text-only quants.** After each
  conversion, the vision tower and/or MTP head tensors are removed from the
  output shards and the index. Which tensors belong to each component comes
  from exllamav3's model classes for the architecture. `--strip-mtp` also
  zeroes the MTP layer count in `config.json`. `--strip-vision` converts at
  `-vb 16` so the tower isn't quantized only to be deleted. The config still
  lists the vision component on most architectures, so enabling vision on a
  stripped quant fails on missing tensors; text inference is unaffected. In
  the dashboard, a "Strip" checkbox sits beside Vision Bits and MTP Bits.
- **`-sct` / `--sc-trace`: use an existing calibration trace.** Takes the
  packed `.safetensors` from `sc_trace.py -co`, or a directory holding
  `cal_trace.safetensors` (another model's `selfcal/`); the trace is read in
  place. With `-sc`, trace generation is skipped and `-scd` is ignored.
  Without `-sc`, quants are plain uniform-bitrate conversions calibrated on
  the trace (`-cd`), with no probe, measurement or recipe, so they need only
  the VRAM of an ordinary conversion. An explicit `--quant-args -- -cd` wins.
  In the dashboard this is the "Existing Calibration Trace" field under the
  BPW row; leave `-sc` off there for the trace-only mode.
- **`-frac`: fractional trellis rates for `-sc` quants** — self-calibrated
  recipes for targets ≤ 4 bpw may use exllamav3 1.5.1's half-integer
  trellis tensors (1.5 / 2.5 / 3.5 bpw), with whole-bit steps from 4 up so
  sensitive tensors can still reach 5–8. Passes `sc_optimize -ks 0.5`;
  fractional recipes are cached as `selfcal/recipe_<bpw>bpw_frac.yaml`, apart
  from whole-bit ones. The vendored `sc_optimize.py` carries a local patch
  for this: upstream's `-ks 0.5` steps by 0.5 all the way to 8 and emits
  4.5 / 5.5 / 6.5 tensors, which convert.py rejects. Requires `-sc` (bare
  flag = every `-sc` BPW, or list BPWs). In the dashboard the `-frac` toggle
  appears once `-sc` is on and marks affected BPWs with yellow stripes on
  the opposite diagonal to `-sc`. Half-integer tensors quantize on a single
  GPU with the generic kernel, so those conversions take longer.
- **`-sc` trace samples with MTP drafting when the donor has an MTP head.**
  If the trace donor's architecture has an MTP component and its checkpoint
  holds the MTP tensors, `sc_trace` runs with `-mtp` for speculative
  decoding. If that run fails for lack of VRAM, the trace is rerun without
  it. The vendored `sc_trace.py` reserves the MTP head's weights and draft
  cache when it sizes the default `-ambs` state slots.
- **chat: Single datasets** — the top-bar **Preference** toggle is now
  **Datasets**, with a new first kind, **Single**, beside DPO and KTO.
  Single saves plain conversations for SFT: `<dataset>.single.jsonl` rows
  of `{"messages": [system?, user, assistant]}` (what the fork's SFT
  trainers read with `--messages-key messages`) plus `node_id` / `source`
  / `gen_system` / `source_row_id` / `model` / `ts` provenance. Capture
  works both ways KTO/DPO do: 💾 on any reply records the conversation up
  to it (click again withdraws; upsert by node id), and the prompt queue
  runs bulk-style — ✗ / Regenerate / Save all & next per batch, or
  unattended via `/api/ratings/bulk` with `kind: "single"` (the server
  batches across prompts and saves each reply as it finishes). System
  Prompt A stays generation-only: the saved system turn is the main
  prompt, the generation prompt lands in `gen_system`. Single is the
  cold-start default kind. `/api/rate` gains a `single` section
  (`completions` or `remove`); `/api/ratings` snapshots report
  `single: {nodes, count}`.
- **`ezexl3 qbench`**: exllamav3's qbench quant-comparison harness (the
  upstream replacement for `compare_q.py`), vendored (`eval/qbench.py` plus
  the `qbench/` package) and driven from the ezexl3 directory layout. A
  project YAML is generated at `<model>/qbench/project.yml` — reference =
  the base model, one entry per `<bpw>/` quant subdir (auto-detected when
  `-b` is omitted) — and reused on later runs so hand-edits survive
  (`--regen` rewrites it; add GGUF/`llamacpp` or HF/`transformers` entries
  for cross-format comparisons). Reference logits are computed once and
  cached (`--cache-gb` cap), a BF16-noise pass measures the self-noise
  floor (`--no-noise-floor` skips it), and KLD comes back as
  mean/median/p90 + confidence buckets with scatter/spread/histogram plots
  in `<model>/qbench/`. Options: `--rows`, `--length`, `--dataset`
  (wiki2/openwebtext), `--template` (none/chat/assistant), `--trace`
  (in-domain testset from qbench_prompts.py), `--ref-engine`
  (exllamav3/transformers). New **QBench** form in the dashboard. Adds
  seaborn + pyyaml as dependencies.
- **chat: `-ngr`/`--ngram-ram`** (CLI flag and load-panel checkbox): load a
  PLE model's hashed n-gram embedding table fully into system RAM instead
  of streaming rows from disk per forward (exllamav3's `-ngr`, needs
  1.4.5+; e.g. Qwen3.8-Flash-Next). Gated on the installed build actually
  exposing the flag — the checkbox is disabled with a hint on older builds,
  and the flag is dropped rather than crashing `parse_args`.

- **`-ngb`/`--ngram-bits` and `-ngf`/`--ngram-file`**: n-gram table controls
  on `repo` and `quantize` for PLE models with hashed n-gram embedding tables
  (e.g. Qwen3.8-Flash-Next). `-ngb` sets bits per weight for the table (1-8,
  exllamav3 default: target BPW rounded); `-ngf` reuses a pre-quantized table
  produced by exllamav3's `util/convert_ngram.py` instead of quantizing it
  again. Both ride the quant-args passthrough, so they reach plain, painted
  and self-calibrated conversions alike. Requires exllamav3 >= 1.4.5 —
  checked up front with a friendly error instead of an argparse crash. In the
  dashboard the two fields live in a collapsed **N-gram** mini block on the
  Repo and Quantize forms (rarely needed, so folded away by default).
- **`mtp -hq`**: high-quality flag for the MTP-only quantization stage,
  matching the integrated conversion's `-hq` (raises the bitrate of select
  MTP layers: attention, shared experts). The default output filename gains
  an `_hq` suffix so plain and `-hq` runs don't collide. Exposed as a
  **High Quality** toggle on the dashboard's MTP form.

### Fixed
- **`-sc` sensitivity measurement on several GPUs no longer claims all of
  system RAM.** Each `sc_measure_parallel` worker sized its pending fan-out
  states at "half of what is available", read after its own reference pass,
  so two workers on a 31B model each took ~47 GB on top of ~12 GB of cached
  states apiece and pushed a 125 GB box deep into swap. The default budget
  is now half of the available RAM divided by the worker count, after
  setting aside the other workers' copies of the cached states (they may
  not be resident yet when a worker reads the figure). An explicit
  `--max-sys` stays per worker. The parallel launcher also registers `-ms`
  in its metadata parser so it is not read as `-m s`.
- **chat: multi-GPU auto split leaves room for LoRA adapters.** exllamav3's
  `-gs auto` packs the first card down to ~0.5 GB before spilling, but LoRA
  tensors are copied onto whichever device their target layer landed on
  *after* the split, so a multi-GB adapter OOMed on GPU 0 while the next
  card sat empty. The chat engine now passes explicit per-device budgets
  (free VRAM minus 0.5 GB minus the adapters' fp16 size, read from the
  safetensors headers) so autosplit spills earlier and the adapter fits.
  An explicit split from the load panel still wins.
- **chat: a failed model load unloads.** An exception anywhere in the load
  (e.g. the LoRA step OOMing after the generator existed) left a half-
  resident model that `/api/status` reported as loaded with zero adapters.
  `load()` now tears everything down on any error and the load handler
  frees VRAM again once the traceback is dropped.
- `ezexl3 readme` without `-b` crashed with a TypeError instead of
  auto-detecting BPW subdirectories (None was passed to the CSV list
  normalizer). Auto-detection now actually happens, and `qbench` relies on
  the same path.

### Removed
- **`-pm` is gone from the CLI and the dashboard.** Parallel mode is the
  default in exllamav3 and its `-pm` is a no-op kept for compatibility.
  `ezexl3 ... -pm` is now an argparse error; `--quant-args -- -pm` still
  passes through harmlessly.

### Changed
- **`-sc` trace generation sizes `-ambs` to the free VRAM on
  recurrent/hybrid/SWA models.** `sc_trace.py` samples the trace through
  the dynamic generator, which clamps its batch to the cache's recurrent
  state slots (`-ambs`), so exllamav3's default of 1 ran Qwen3-Next /
  GPT-OSS / Gemma-4-style models one conversation at a time. Upstream
  recommends `-ambs 32`, but one slot can cost over a GiB (the 50 SWA
  layers of a Gemma 4 31B: 1.17 GiB each), which does not fit next to a
  31B model on two 24 GB cards. The vendored script now probes the module
  tree and the cache it is about to build, before loading, and defaults to
  as many slots as fit in free VRAM next to the weights and the KV cache
  (capped at 32, using exllamav3's own storage accounting, with 1.5 GB per
  device kept back for the autosplit reserve and load-time transients).
  Dense models keep 1, `-swa_full` models have no slots to size, and an
  explicit `-ambs` still wins. `sc_measure.py` is unaffected: it runs
  cacheless forwards and has no `-ambs`.
- **`-sc` scripts re-vendored from exllamav3 master (v1.5.1).** Upstream
  merged the layer-streaming measurement (PR #364), so that part of the
  `sc_measure.py` local patch is gone; what remains local is the
  `sc_measure_parallel` worker support (module assignment, `--resume-from`,
  shard inventories, per-worker RAM budget). Picked up with it: sensitivity is
  now measured per target group rather than per tensor (attention q/k/v, MLP
  gate/up, GDN qkv/z, and each MoE layer's routed experts are perturbed
  together and get one bitrate), `sc_optimize.py` ties `q_proj` with
  `k_proj`/`v_proj` by default and gains `--k_step 0.5` for half-integer
  trellis rates, and `sc_trace.py` writes one calibration row per
  conversation from position 0 with a `lengths` tensor instead of slicing a
  concatenated stream. Needs exllamav3 >= 1.5.1, whose calibration reader
  honours `lengths`. A measurement JSON from before this change resumes, but
  its q/k/v and gate/up tensors are re-measured as groups.
- **Remaining vendored eval scripts re-synced with exllamav3 master.**
  `model_diff.py` and the qbench streaming engine prepare inputs the way
  `Model.forward` does and copy module outputs that alias a shared workspace
  (hyperconnection models); `ppl.py` gains `-t` for pre-tokenized test rows
  and derives the HF device map from `-gs`; `eval_longctx.py` and
  `qbench_prompts.py` take their chunk size from `-chunk_size`, and
  `qbench_prompts.py` adds `--lang zh`. The temporary `dev` pins on
  `eval_perf.py`, `model_diff.py` and `ppl.py` are back on `master`. The
  qbench engine keeps its local per-device noise generator patch.
- **`-sc` sensitivity measurement streams the model once per pass instead of
  once per experiment.** Layer streaming used to replay the whole suffix
  (perturbed layer → lm_head) from disk for every tensor × noise level ×
  draw. It now fans out the way exllamav3's conversion measurement
  (`measure_model.py`) does: each module is loaded once, every pending
  perturbed state advances through it, and new experiments spawn from the
  cached boundary state, so the pending batch grows with each noise site and
  the last module consumes them all into KL. Pending states live in system
  RAM; `--max-sys GB` caps them (default: half of what is free) by splitting
  the target modules into passes, and results commit per pass so an
  interrupted run resumes from the last completed pass. Resident
  (full-model) mode is unchanged and both paths produce identical output.
- **Vendored `convert_mtp.py` re-synced with upstream** (now tracked from
  `master`): picks up the `-hq` argument and the per-layer bpw reporting fix
  (bytes were previously accumulated across modules, inflating the reported
  bpw of later layers).
- **Self-calibrated quants (`-sc`)**: BPWs painted with `-sc` (CLI or the new
  dashboard paint button) are built through exllamav3's experimental
  optimization pipeline instead of the uniform allocation: a self-sampled
  in-domain calibration trace (`sc_trace.py`), per-tensor error anchors from
  an existing quant (`sc_rfn_probe.py`), shaped-noise sensitivity measurement
  on the unquantized model (`sc_measure.py`), a per-tensor bitrate recipe per
  target BPW (`sc_optimize.py`), and conversion with `-rcp`/`-cd`. Works on
  any BPW, integer or decimal; requires exllamav3 >= 1.4.3 (checked up
  front). Stages write plain files under `<model>/selfcal/` and resume where
  they left off. The four `sc_*` scripts (plus `eval/qbench_prompts.py`,
  which `sc_trace.py` imports) are vendored from upstream since the wheel
  doesn't ship them.
- **`-hb`/`--head-bits`**: head bitrate as a real numeric option (1-8) on
  `repo` and `quantize`, replacing the fixed `-hb 8`-or-default choice. The
  dashboard's `-hb 8` paint button is now a **Head Bits** number box; the
  `-hb8` CLI paint flag still works but `-hb` wins when both are given. The
  value also flows into self-calibrated recipes.
- **`-vb`/`--vision-bits`**: vision tower bitrate (1-8, or 16 = unquantized)
  on `repo` and `quantize`, with a matching **Vision Bits** number box in the
  dashboard.
- **chat: Laguna prompt format** (`laguna`, auto-detected from the model
  name): Poolside's Laguna-S-2.1 wire format —
  `<system>…</system>\n<user>…</user>\n<assistant>…</assistant>\n`, stopping
  on `</assistant>`. The load-bearing detail is that *every* assistant turn
  opens with a think block — an open `<think>` when thinking is on, a bare
  `</think>` when off — and the no-think render drops reasoning spans from
  history. Note the format emits no BOS and sets `add_bos` False even though
  the template opens with `〈|EOS|〉`: this tokenizer's `TemplateProcessing`
  post-processor prepends that token on every encode, so writing it here as
  well would tokenize to `[2, 2]`. Verified against the real model's
  tokenizer to land exactly one.
- **chat: `jinja` prompt format**: renders through the loaded model's own
  chat template instead of a hardcoded format — the same file an inference
  server applies. Resolved the way HF transformers does:
  `chat_template.jinja`, then `chat_template.json`, then the
  `chat_template` key of `tokenizer_config.json` (named-template lists
  supported). Stored replies are split back into `reasoning_content` and
  `content` at `</think>` so reasoning templates render history correctly,
  and `enable_thinking` follows the Think toggle. The renderer supports
  HF's `{% generation %}` tag, which plain jinja2 rejects outright and
  which Laguna's template uses. A leading BOS written by the template is
  dropped when the tokenizer is going to prepend one anyway (detected by
  probing, not assumed) — otherwise Llama 3, Gemma, Mistral and Laguna
  would all get a doubled BOS from render-then-encode. Opt-in only:
  auto-detect never selects it, so existing models keep their hardcoded
  format unless you explicitly pick `jinja`.
- **chat: CPU offload controls** (load panel → collapsible *CPU Offload*):
  exposes exllamav3 1.3.0's MoE expert offload (`-mcl`/`-mclt`), the
  second-tier CPU KV cache (`-ccs`), and the draft-model/MTP equivalents.
  Expert weights live in system RAM in a spawned worker process, trading
  speed for VRAM so a model larger than total VRAM can load at all.
  Verified end-to-end: Laguna-S-2.1 (59.8 GB) loaded on 48 GB of VRAM with
  24 of 48 layers offloaded — 30.8 GB VRAM + 29.4 GB RAM, generating at
  ~1.8 tok/s on 8 cores. Each knob is gated on the running exllamav3
  actually exposing it, so older builds load exactly as before and the
  controls grey out with an explanation. Because exllamav3 only offloads
  **mul1**-codebook experts (others silently fall back to GPU), the panel
  reads the selected model's safetensors index and says up front whether
  its experts are eligible. Settings persist in `ui.json`. Note: MoE
  offload is layer-split only and cannot combine with tensor-parallel.
- **chat: Off capture mode (new default)**: the top-bar preference-capture
  toggle gains an Off position for normal chat — no rating controls, no
  duels, nothing written. Unknown or unset persisted `ratings_mode` values
  fall back to Off.
- **chat: DPO duel judgment controls**: each duel candidate now carries
  ▲ chosen / ▼ rejected / ✗ failed marks (▲/▼ exclusive across the duo,
  ✗ allowed on one or both). A Regenerate button replaces just the ✗
  candidates with fresh generations — the kept candidate's text and mark
  survive — and a Commit button (enabled once one ▲ and one ▼ are set)
  writes the chosen/rejected pair and continues from the chosen reply.
  Replaces the one-click "Prefer A/B" buttons; Skip still continues
  without recording.
- **chat: DPO generation prompts (contrastive spoofing)**: sidebar
  System Prompt A/B fields override the system prompt at generation time
  for duel candidates A and B (blank = main prompt), so one candidate can
  be biased toward the target behavior and the other away from it —
  RLCD-style contrastive pairs with a human judge. The dataset's `prompt`
  column always keeps the main system prompt; the generation prompts are
  recorded as `chosen_system`/`rejected_system` metadata columns the
  trainer ignores (null when unspoofed). `/api/chat` gains an optional
  `system_prompts` list (per-candidate, validated against `n`);
  regenerating a ✗ candidate re-uses its own slot's prompt; a "sys" tag
  on a candidate shows the prompt it was generated under.
- **MTP tensor quantization** (`ezexl3 mtp` + dashboard MTP tab): wraps
  exllamav3's new `util/convert_mtp.py` (dev branch). Quantizes just the
  MTP tensors from a base checkpoint into a standalone `.safetensors`
  file that can be dropped alongside a legacy quant's weights to enable
  MTP speculative decoding. Skips if the output file already exists.
- **chat: GPT-OSS (harmony) prompt format** ported from exllamav3 dev,
  with model-name auto-detection (gpt-oss / gpt_oss / gptoss).
- **chat: preference-data capture (KTO / DPO)**: 👍/👎 buttons on assistant
  messages write KTO rows; 👍×👎 among sibling regenerations auto-generates
  DPO pairs, and a ⚖ button records explicit preferred-sibling pairs.
  Rows land in `<datasets_dir>/<name>.{kto,dpo}.jsonl` in exactly the
  column format the exllamav3 fork's `training/qlora_train_pref.py` reads
  with its default keys (prompt / completion / label, prompt / chosen /
  rejected) — a collected dataset trains with zero conversion. The prompt
  column stores the full conversation history as {role, content} turns
  (the trainer currently uses system + last user turn; full history is
  kept for future multi-turn training). Dataset name and directory are
  configurable in the sidebar (persisted to `ui.json`); ratings are keyed
  by conversation-tree node id, so re-rating updates in place and marks
  restore across sessions. New endpoints `GET /api/ratings`,
  `POST /api/rate`; new module `ezexl3/chat/ratings.py`; hand-edited or
  externally appended JSONL lines are preserved verbatim.

### Changed
- **Vendored eval scripts pinned to dev for exllamav3 v1.0.0 prep**:
  `model_diff.py`, `ppl.py`, and `eval_perf.py` re-vendored from upstream
  **dev** (was master) to track the v1.0.0 staging branch. `model_diff.py`
  gains cache-quant simulation and sweep modes (`-cq`, `-cca`, `-cqs`,
  `-cqsf`), `-l/--length`, `-nr/--no_reconstruct`, and `main()` now returns
  the KL divergence; `ppl.py` gains MXFP4/gpt-oss dequant handling and
  `-hf_d/--hf_device`; `eval_perf.py` picks up an inert warmup-loop wrapper.
  `VENDOR_MANIFEST.json` source URLs and hashes updated to dev, with a
  `note` marking these as a temporary pin — revert to master once v1.0.0
  merges. The remaining five vendored scripts are byte-identical on dev.
- **KL divergence orientation**: model A is now the quant and model B the
  base, so the reported KL(A, B) is KL(quant ‖ base) — per turboderp's
  guidance. Previously the direction was reversed. KL values measured
  before this change are not directly comparable (KL is asymmetric);
  delete the affected rows from the measurement DB and re-run `measure`
  if you need consistent numbers within one model's table.

## [0.1.0] - 2026-04-16

First tagged release. `ezexl3` wraps the exllamav3 quantize + measure +
report workflow into a single command and ships a dashboard + chat UI
on top of it.

### Added
- **Dashboard** (`ezexl3 ui`): web dashboard on port 8801 with SSE-streamed
  terminal, GPU auto-detection, clickable subcommand forms, resizable
  split panel, and a KL / PPL tab with live measurement table + SVG
  graph.
- **Evals tab**: live perf chart (dual-axis, dark-mode) beside the
  measurement tables, live catbench grid, trimmed to KL / PPL / perf /
  catbench.
- **Chat UI** (`ezexl3 chat`): lightweight web chat with a branching
  conversation tree, regeneration, message editing, sibling navigation,
  GPU picker, configurable cache size / quantization.
- **Full pipeline** (`ezexl3 repo`): interleaved quantize → verify per
  BPW (halts on error), multi-GPU queue with KL + PPL running in
  parallel, optimized-BPW workflow with automatic integer-neighbor
  back-fill, HuggingFace-ready README with embedded SVG graph.
- **Single-stage commands**: `quantize`, `measure`, `readme`, `evals`,
  `upload`, `chat`, `ui`.
- **Template system**: `basic`, `fire`, `green`, `punk`, plus custom
  templates via `--template`.
- **Catbench** (`-cb`): SVG kitten generation at every BPW with VRAM
  pre-flight, multi-sample selection, batch grid assembly in the final
  README; `-cb N` selects sample count (default 3).
- **Measurement DB**: KL divergence + PPL over 200k tokens, perf detail
  DB (`perf_db`), long-context eval, sequential multi-GPU perf runs,
  model-name confirmation gate with graph regeneration.
- **Headless + passthrough**: `--no-prompt` / `-np`, `--no-verify` / `-nv`
  legacy batch mode, `--quant-args --` and `--measure-args --`
  passthrough.
- **Chat prompt formats**: `gemma4`, `qwen35`, plus upstream drift tests
  that fail loudly if vendored templates diverge.

### Changed
- Measurement CSV exports only populated columns.
- Quant and measure queues sort numerically instead of lexicographically.
- UI upper panel starts at 90 %, snaps to 50 % on Run / Create / Upload.
- Upload dry-run defaults to on; locks spawn unlocked; Measure re-locks
  `MODEL`; Resume button removed.
- `Data` tab renamed to `KL / PPL`; evals chart laid out beside tables.

### Fixed
- Perf cache sized at 2 × `max_length` end-to-end so the final gen
  iteration (`past_len = max_length`, +100 forward tokens) no longer
  overflows (#255, #256).
- Per-length perf results collapse onto a single updating line;
  exceptions now surface in the failure summary (#254).
- `measure`: `TypeError` from missing `prompt_for_model_name` in the
  `repo.py` wrapper (#253).
- `repo_measure`: eval done-message accuracy, interim CSV export,
  partial-result persistence on error, no more silent failures
  (#236, #250).
- `quantize`: `calibration_data` import path for newer exllamav3 (#243).
- `exl3`: top-level `exllamav3` imports guarded against namespace-
  package installs (#245).
- SSE stream regressions introduced by the `repo.py` refactor (#235).

### Known limitations
- The `eval_perf.measure_prefill` / `measure_generate` monkey patch in
  `ezexl3/perf_runner.py` is pragmatic but fragile — every exllamav3
  bump needs a diff-and-re-apply review. Will be revisited if upstream
  grows a proper progress hook.
- UI JS is pre-module (every file is window-global); migration to ES
  modules is deferred to a later release.
- `ezexl3/repo.py` is a thin re-export wrapper whose hand-written
  signatures have drifted once (#253); consolidating to
  `from .repo_measure import …` is a candidate for 0.2.
- Several `32768` defaults (evals.py, perf_runner.py, cli.py, UI JS) are
  not yet centralised behind a shared constant.
