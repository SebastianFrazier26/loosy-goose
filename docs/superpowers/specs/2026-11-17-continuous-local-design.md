# Continuous loosy for open-weight models (2026-11-17)

Status: design, awaiting user approval. Branch `feat/continuous-local`.

## Intent and why

Loosy loses to a frontier-model summary, but it beats every local summary we tested by 0.26–0.34, and
continuous freeze-mode loosy beats threshold loosy by about 0.04 when no frontier model is in the loop
(`docs/results/exp_continuous_f.md`). So the user is repositioning loosy: it becomes **a compaction strategy
for agents running on open-weight models** such as Qwen, not an add-on for Claude.

There is also a second reason, which is a hypothesis to test rather than a measured fact. On local hardware,
re-reading the prompt (prefill) dominates each turn. Freeze mode never rewrites old text, so a local server's
prefix cache stays valid. Freeze mode's lower uncached-token count should therefore become real seconds saved per turn.

The work has two parts, which run in parallel (user's call):

- **A. The Qwen test.** Old (threshold) loosy and continuous loosy against Qwen summarizing itself, all answered
  by Qwen on the laptop's GPU.
- **B. The feature.** Continuous freeze-mode compaction as a shipped part of loosy-goose, usable in front of a local
  open-weight model.

## Decided by the user

- The target is open-weight models, starting with Qwen. The Claude Code integration is set aside.
- Testing runs locally on the user's 16 GB M5 MacBook, on its GPU, through MLX.
- Test A compares old loosy against summary compaction where Qwen writes the summaries.
- B starts now, alongside A, and does not wait for A's result.

## A. The Qwen test

The question: when the agent's own model is Qwen, which compaction keeps the most of the session?

- **Data.** Set F (25 transcripts, 75 checkpoints, C = 65%), reusing its stored probes, simulations and arms
  (`experiments/continuous/`). No new probes are written.
- **Answerer.** Qwen3-8B, 4-bit MLX (`Qwen/Qwen3-8B-MLX-4bit`, already cached locally), with greedy decoding and thinking off.
  It runs through mlx-lm 0.32.2, with the Metal cache cap from `lsum.py`.
- **Grader.** Sonnet 5.5, unchanged, so the results stay comparable with every earlier run.
- **Arms.** All at threshold-matched context size:
  - `full`, the whole history. It fits Qwen3's 32k window, since the set F maximum is about 19k o200k tokens. This
    must be checked in Qwen's own tokenizer, and any checkpoint over the limit is reported, not silently cut.
  - `qthresh`, threshold compaction with **Qwen3-8B writing its own summaries**. This is what a Qwen agent would do on its own.
    It uses the same event schedule and the same 0.33·C target as `thresh`, and reuses the `lsum` prompt and code.
    About 50 local summary generations.
  - `tloosy`, old loosy at the threshold (stored contexts).
  - `cfrzm`, continuous freeze (stored contexts).
  - `cdec` is left out of A: it was null against `cfrzm` on set F, and costs more cache.
- **Cost.**
  - About 300 local answer generations and about 50 local summaries. My estimate is 30–90 s each at 8B, so 3–7 hours, run in the background.
  - About 300 Sonnet grading calls, capped at 360, stopping on a spend limit.
- **Latency side-measurement.** On 3 set F transcripts, replay every turn through `mlx_lm` with prompt-cache reuse
  for `qthresh`, `tloosy` and `cfrzm`, and record prefill seconds per turn. This tests the cache hypothesis in wall-clock terms.
- **Version stamps.** The answerer model is part of each record key (the existing exi `Model`). `qthresh` gets `QTHRESH_VERSION = 1`.
- **Reading, fixed before the data:**
  - If `cfrzm` or `tloosy` beat `qthresh` (paired, sign p<0.1), loosy is the better compaction for Qwen agents.
  - `cfrzm` − `tloosy` repeats the continuous-vs-threshold test with a Qwen answerer.
  - If `cfrzm` costs clearly less prefill time per turn, the cache hypothesis is confirmed.

## B. The feature

**Goal.** An agent talking to a local open-weight model gets continuous freeze-mode compaction without changing
its own code.

- **A library core** in `src/loosy_goose/continuous.py`: a `FreezeCompactor` that takes the full message list
  each turn and returns the compacted list.
  - It keeps the measured policy: a verbatim tail of 4k tokens, 4k chunks, and keep 0.6, which is `cfrzm`'s calibrated setting.
  - It compresses a chunk once, as it ages out of the tail, with the shipped selector. A frozen chunk is never rewritten.
  - Its state survives restarts: it is saved to disk, keyed by a conversation id.
  - It is deterministic, so the same history gives the same output.
  - Messages are the OpenAI chat format (`role`/`content`, including tool calls and tool results). The existing generic
    `[{role, content}]` loader is the starting point.
- **An OpenAI-compatible proxy** (`loosy-goose proxy`): a local HTTP server that sits in front of any local server
  speaking the OpenAI chat API (mlx_lm.server, Ollama, LM Studio, llama.cpp, vLLM).
  - It rewrites `messages` through the compactor, then forwards the request.
  - It streams responses back unchanged.
  - It binds to localhost only.
  - It never stores or logs message content beyond the compactor's own state.
  - It passes auth headers through without recording them.
- **Opt-in.** It is a new extra, kept out of the default install, and it does not change existing CLI or MCP behaviour.
- **First target.** The first target is `mlx_lm.server`, because MLX is already the local stack. End-to-end smoke test: an agent loop of a few turns
  against `mlx_lm.server` with Qwen3-4B through the proxy.
- **Tests.**
  - Core: freezing never mutates frozen chunks; output is deterministic; state round-trips through disk; tool-call/result pairs are never split; the tail is kept verbatim.
  - Proxy: smoke tests only, per repo convention.
- **Docs.** A README section and a CHANGELOG line, written as the work lands, not at the end.

## Non-goals and anti-goals

- **Not a Claude Code integration.** The user set that aside.
- **No model calls inside the compactor.** It stays extractive, local and free, which is the whole point.
- **Anti-goal:** a proxy that quietly changes what the model sees without saying so. Each compacted request carries
  the same "earlier part compressed" header the experiments used.
- **Anti-goal:** a proxy that becomes a security hole, through exposure off localhost, logged keys, or stored transcripts left beyond the compactor state.

## Left to the builder

- HTTP framework choice. The repo norm is FastAPI for new services; a dependency-light standard-library server is also fine if justified.
- How a conversation id is derived when the client sends none. My default is a hash of the system prompt plus the first user message.
- Exact module layout, provided the core is testable without the proxy.

## Builder-check answers (agent's calls, 2026-11-17)

- **Compacted message shape.**
  - The original system prompt is kept as is.
  - The frozen prefix is rendered as flat text, as measured: `render_segments` plus the "earlier part compressed" header. It is sent as one synthetic `user` message after the system prompt.
  - The verbatim tail follows as the original messages, with their tool calls and results intact.
  - This matches what was tested and can never orphan a tool result. Old tool calls become prose inside the prefix, which is exactly what the experiments measured.
  - A tail cut never separates an assistant tool call from its tool results: the tail boundary moves earlier to keep them together.
- **History that is not an extension of the stored state** (an edit, a regenerate, a branch, a client-side compaction, or an id collision).
  - Each frozen chunk stores a hash of the source messages it covers. If any stored chunk's source no longer matches, that chunk and every later one is dropped, and they are recompressed from the incoming history.
  - Determinism means the result equals a fresh run. It is slower once, which is acceptable.
- **`qthresh` events in test A.**
  - `qthresh` finds its own compaction events from its own summary lengths, which is what a Qwen agent would actually do.
  - Its mean context per turn is reported next to the others. If it lands more than 10% off `thresh`'s, the report says so, and the comparison is read as accuracy at the context size each arm reached.
- **Token units.** o200k (`tokens.count_tokens`), for parity with the calibrated settings. There is no per-backend tokenizer.
- **Spend limit.** The existing harness stops on a 429 or spend-limit error from the CLIs. The call cap (360) is the hard limit, and no dollar figure is set.

## User answers (2026-11-17)

- **Overflow: decay the oldest.** The compactor freezes as measured. When the context nears a set share of the model's window, it merges and recompresses its oldest chunks: the `cdec` tier merge from `experiments/continuous/sim.py` (merge `m` chunks, recompress at keep `k`), applied oldest-first until the context fits. This keeps long sessions bounded. On set F, `cdec` tied plain freeze on accuracy at about 6% more uncached tokens.
- **Start point: measure both.**
  - Test A gains a fifth arm, `cfrzg` (gated freeze). It passes the history through untouched until the context exceeds 50% of Qwen3's 32k window, then freezes from that point. `cfrzm` stays as the always-on arm.
  - Paired comparison: `cfrzg` − `cfrzm`. Context and uncached cost for `cfrzg` are reported as for every arm.
  - The 32k window is measured in o200k units, for parity with the calibrated settings, so the gate is 16,000 o200k tokens.
  - That adds about 75 Qwen answers and 75 grading calls, and the grading cap rises from 360 to 450.
  - The feature supports both modes with a `start_at` setting (a share of a configured `window` size, or 0 for always). Its default is chosen from test A's result: the gate wins only if `cfrzg` beats `cfrzm` at a sign test p below 0.1, and otherwise the default is always-on.

## User answers, round 2 (2026-11-17): open-weight only

- **No closed models anywhere** in these tests. Claude and OpenAI models are out for answering, summarizing, grading and probe writing. Loosy is measured solely on, and for, open-weight models.
- **Grader and probe writer:** Mistral-Nemo 12B Instruct (2407), 4-bit MLX (`mlx-community/Mistral-Nemo-Instruct-2407-4bit`, Apache-2.0, 6.9 GB, verified on the hub 2026-11-17). It is a different family from Qwen, so neither the answerer nor the summarizer grades itself.
- **Probes are regenerated** with Mistral-Nemo for all 75 set F checkpoints, using the exi probe prompt. The stored GPT probes are not used.
- **Consequences** (agent's notes):
  - Every generation is local, so there is no API call cap. The limit is wall-clock. The estimate is about 875 local generations: about 75 probes, about 50 Qwen summaries, about 375 Qwen answers and about 375 Nemo grades. At 30–90 s each, that is roughly 10–20 hours. Phases run one model at a time and are resumable.
  - Results are a new, standalone set. They are not comparable number for number with the Claude-answered set F results, because the grader and probes differ. Comparisons are within this run only.
- **Wording.** "OpenAI-compatible" in this design means only the chat request format that local servers (mlx_lm.server, Ollama, LM Studio, llama.cpp) speak. No OpenAI model is involved, and the docs call it "the chat API format local servers speak".

## Stage Q log

- **2026-11-17, run path built** (`run.py --set F --answerer qwen3-8b`). Smoke calls through `local.mlx_runner` on this machine:
  Qwen3-8B load 8.7 s, a 37-token reply in 5.3 s; Mistral-Nemo download plus load 58.2 s, a 21-token reply in 31.1 s.
  `--plan`: 75 Nemo probes (`probes.nemo1`), 50 Qwen summaries (placeholder schedule), 375 Qwen answers and 375 Nemo grades:
  875 local calls, 0 API calls. The runner cap is 2,000 invocations, a runaway guard only.
  `--dry-run` mean context per turn: full 18,827, qthresh 12,449 (placeholders; thresh's real figure is 12,342), tloosy 12,482,
  cfrzm 12,355, cfrzg 12,717.
- **Correction to section A.** `full` does not always fit Qwen's window. 15 of 75 full checkpoints (4 at 75%, 11 at 100%)
  are over 31,232 Qwen tokens. The largest full context is 50,673 o200k tokens, against the stated maximum of about 19k.
  Those answers are never queued (each is recorded in `qwen_failures.jsonl`), the context is never cut, and the report lists them.
- **2026-11-17, fix round 1 (controller rulings).**
  - **Scoring `full` per checkpoint.** Each arm − full row is now scored per checkpoint. The difference is taken only at checkpoints
    where `full` has a grade, then averaged within each transcript, and the bootstrap and sign test still resample transcripts.
    Each row prints n as both transcripts and checkpoints, so no transcript is dropped for a missing full checkpoint. Pairs between
    compacted arms, and the arm table, stay per transcript with all three checkpoints required.
  - **Over-window answers.** They are skipped when the job is built, not refused by the runner, because `call_with_retry` would retry
    a refusal, with sleeps, even though the prompt can never fit.
  - **Failed summaries.** A qthresh summary that fails is recorded, with the key `qsum|<label>|e<k>`, and that transcript's qthresh
    arm is skipped. The run goes on.
  - **Nemo tokenizer.** It loads with `fix_mistral_regex=True` (transformers 5.16.1) in both `local._tokenizer` and the `mlx_lm`
    load. Without the flag, mlx_lm's local-path tokenizer load warned of an incorrect regex; with it, the warning is gone.
- **2026-11-17, final-review fixes (controller rulings; no GPU used, nothing generated yet).**
  - **Chunked Nemo probes.** Whole-history probe prompts reached 53k Nemo tokens, which would not fit 16 GB. The pre-tail history
    is now split at turn boundaries (a single turn over the cap is halved at line breaks) into segments of at most 12,000 Nemo
    tokens (`experiments/continuous/probe_segments.py`). The 10 probes are shared out by token share, at least one per segment.
    Each segment is its own `probes.nemo1` record, keyed `<label>@<pct>#s<i>`, and a checkpoint's probe set is the segments' probes
    in order. A segment reply must hold at least 3-in-10 of the probes asked (one at minimum), and only the first n count.
    `--plan`: 184 segment jobs for 75 checkpoints; the largest prompt is `swe-gym_row129@75#s1` at 12,090 Nemo tokens.
    A bounded recent window was rejected because it would favour tail-heavy arms. The cost: probes cannot span segments.
  - **MLX RuntimeError.** `local.mlx_runner` catches it (out of memory included), frees the Metal cache and raises a
    non-transient `CallError`, which the Runtime records before moving on. The qthresh summary loop records it, drops the
    generator and builds a new one for the next job.
  - **Attempts and resume.** `call_with_retry` gives `mlx` models a single attempt on invalid replies and non-transient errors,
    since greedy retries would be identical (other models are unchanged). Keys in `qwen_failures.jsonl` are skipped on resume and
    over-window answers are no longer re-recorded. `--retry-failed` calls them again.
  - **Report.** New: a table of expected, answered and graded checkpoints per arm; failure counts (probe segments, summaries,
    answers, over-window answers, grades); a note that the arm table's full row covers only transcripts whose three checkpoints all
    fit; and the ratio of Qwen summary tokens to target over the cached summaries.
  - **lsum cache.** Writes are atomic (temp file plus rename). A torn file is treated as a cache miss. Keys and content are
    unchanged.
  - **Latency warmup.** It is now one CHUNK (2,048 tokens) instead of 256.
  - **`--labels L1,L2`.** Qwen path only: it restricts the run to the named transcripts, with keys identical to the full run, and
    writes the report to `qwen_labels_report.md` only. `--plan` prints the largest Nemo probe prompt and the largest Qwen `full`
    answer prompt that is queued: `swe-gym_row409@75`, 30,755 Qwen tokens. `--set F --plan` without `--answerer` still shows
    0 pending.

- **2026-11-21 — Nemo probe generation fix (pilot `--labels swe-gym_row409,swe-gym_row129`).**
  - **Finding.** With `probes.nemo1`, 9 of 12 Nemo `probe_gen` calls failed with "invalid reply after 1 attempts": Nemo ignored the
    JSON-only instruction and wrote numbered markdown `**Q:** / **A:**` lists, so only one checkpoint was graded.
  - **Fix (local `probe_gen` only; Haiku/Sonnet prompts and keys unchanged).** `local.probe_gen_prompt` prefills the assistant turn
    with `{"probes": [{"q": "` (`PrefilledPrompt`; the runner continues from it and stores prefill plus continuation), says "single JSON
    object, no introduction, no markdown, no numbering", and gives a bare `<question>`/`<short answer>` format line. Up to 3 attempts
    (`call_with_retry` reads `max_attempts` from the prompt object); attempts after the first sample at temperature 0.7, because greedy
    repeats the same reply. `close_probe_json` appends the one brace Nemo forgets after the array (`...}]`); the strict validator
    (`parse_segment_probes`: JSON, q and a present, at least 3 in 10 of the asked count) is unchanged.
  - **Detours, kept as evidence.** `nemo2` used a concrete one-shot example; Nemo copied its values ("src/app.py", "42") into probes, so it
    was dropped (`nemo3`). `nemo3` still failed 2 of 17: greedy decoding fell into a repetition loop on a directory-listing segment
    (1,536 tokens), and sampled retries ended `}]` without the closing brace. The brace repair gave `nemo4`.
  - **Result (`probes.nemo4`).** 17 of 17 segments valid: 10 on the first attempt, 5 on the second, 2 on the third. Probe generation
    took 1,247 s of call time (about 21 min wall including the Nemo load; the greedy loop and retries dominate the slow calls).
    The pilot then answered 27 and graded 30 calls with 0 failures after `--retry-failed`; all arms graded 6 of 6 checkpoints (full 3 of
    3, three over the Qwen window).
  - **Skip-logic note.** Probe keys carry the condition, so `nemo1`-`nemo3` failures never match `nemo4` keys, and the report counts only
    probe-segment failures of the current version. Grade and answer keys do not carry the probe version: two `grade_probe` failures recorded
    under `nemo3` were skipped on the `nemo4` run until `--retry-failed`. After changing a probe version, rerun once with `--retry-failed`.

- **2026-11-22 — failure analysis and local retry fixes (resume of the full set F Qwen run, 33 failures).**
  - **Causes**, read from the replies (grader and answer replies from the failure log; the 8 current `probes.nemo4` probe failures and
    the 3 answer failures replayed through the runner):
    - `probe_gen` (8 current): 4 replies ended `..."a": "x"}}]` (the item's brace doubled, the object's brace missing), and
      `close_probe_json` then appended a brace to that, giving `}}]}`. 1 reply had one stray extra `}` at the end. 2 greedy replies
      looped on one question until the 1,536-token cap (40 and 55 copies). 1 was a real short reply (2 probes, one a placeholder,
      under the 3-in-10 share).
    - Qwen `probe` (3 recorded keys): raw tab characters inside JSON strings (Qwen copies `cat -n` output, `"    16<tab>"`);
      `json.loads` rejects control characters inside strings.
    - Nemo `grade_probe` (22 keys): 17 replies used the label `UNKNOWN`/`unknown`, copying the candidate answer instead of grading
      it as `wrong` (the prompt says an UNKNOWN candidate is wrong); 1 used `wrong|partial`; 4 put `/* ... */` comments after labels.
      Every one was one attempt, because mlx models got one attempt on invalid replies.
  - **Fix (local jobs only; closed prompts, models and keys unchanged).** `run.answer_job` and `run.grade_job` wrap the prompt in
    `local.prefilled` (`{"answers": {"1": "` and `{"grades": {"1": "`, 3 attempts, sampled retries). The prompt text is unchanged,
    so `prompt_sha`, keys and every stored successful record stay valid and only missing keys were called. Repairs on a prefilled
    reply, in order: `escape_string_controls` (raw control characters inside strings only), `close_probe_json` (now also swaps
    `}}]` to `}]}`), `drop_extra_closing_braces` (a complete object followed only by `}`). The validators are unchanged: grade count
    and labels (`correct`, `partial`, `wrong`) are still strict. The retry counter moved from a hash of the prompt text to the prompt
    object, so two grade prompts with identical text cannot make the second start sampled.
  - **Report.** The failure log is append-only, so keys fixed by a later run were still counted; `open_failures` drops keys that now
    have a stored record.
  - **Result.** The resume made 93 new calls. Open failures: probe segments 0, answers 0, 19 grades, plus 16 answers over the Qwen
    window. All 19 are `UNKNOWN` labels (4 also carry comments) that survived 3 attempts. Paired transcript n went from 13-14 to
    18-20 between compacted arms; the rows against full cover all 25 transcripts.
- **2026-11-22 — `UNKNOWN` grades, `start_at`, and an interim report (user rulings).**
  - **`UNKNOWN` label (user: map to wrong).** In the 19 open grades Nemo copied a candidate's `UNKNOWN` into the label. The grader
    prompt already says an `UNKNOWN` candidate is wrong, so `local.unknown_grade_to_wrong` reads the label `unknown` (any case) as
    `wrong` on local grade replies only. Prompt, keys and the validator are unchanged. Rejected: tightening the prompt (new
    `prompt_sha`, every stored grade re-run) and leaving the keys ungraded.
  - **`start_at` (user: no gate).** `cfrzg - cfrzm` is -0.001 (p = 1.0), so the feature keeps `start_at = 0.0`, which was already
    the proxy's default. Nothing changed in code.
  - **Retry of the 19 grades: 8 done, 11 open.** The first attempt (02:10) ended after one grade when the session stopped. The
    second (17:11) graded the rest of the 8 and then stalled for 20 minutes with the GPU idle and was stopped: another project's MLX job had
    started on the same GPU 20 seconds earlier, and the two together did not fit in 16 GB (the other job logged Metal
    out-of-memory errors). No grade was recorded as failed by the stall; the 11 keys are simply not re-called yet. The report
    was regenerated from the checkpoint (930 local calls): pairs between compacted arms now cover 21-23 transcripts.
  - **Interim numbers (11 grades open).** cfrzm - qthresh +0.116 [+0.08, +0.15], p < 0.001, n = 21. cfrzm - tloosy +0.043
    [+0.02, +0.07], p = 0.001, n = 22. qthresh - tloosy -0.069, p = 0.004, n = 22. Against full (per checkpoint, 25 transcripts):
    cfrzm -0.008 (p = 0.80), tloosy -0.035 (p = 0.08), qthresh -0.104 (p = 0.001). The direction and size of every row matched the
    n = 13-14 and n = 18-20 reports.
- **2026-11-22 — latency replay run once; timings discarded.**
  - **Run.** `latency.py --set F --n 3 --arms qthresh,tloosy,cfrzm`, 00:34 to 02:09. Mean prefill seconds per turn: qthresh 14.2,
    tloosy 24.1, cfrzm 22.5.
  - **Why the numbers are not used.** The dry run gives every arm about the same new tokens per turn (1.3k-2.0k), yet the
    per-turn rows show the same workload at very different speeds: about 450 new tokens on a 20k context took 1.2 s early in the
    first transcript and 20-35 s later, and throughput per (arm, transcript) ranges from 57 to 416 tokens/s. The other project's
    generation job ran on the same GPU from about 01:02 to 02:07, inside the replay's window, and the slow turns begin either after
    that or once a context nears 29k tokens on this 16 GB machine. The run cannot separate the arms from the contention. The cache
    trimming was checked by reading mlx-lm's `KVCache`: a trim only moves the offset, and `reused`/`new` in the rows match the dry
    run, so no trimming defect was found.
  - **Also biased as tabled.** qthresh and tloosy skip their over-window turns (7 and 9) while cfrzm skips none, so cfrzm's mean
    includes the longest contexts. A fair table needs the mean over turns that every arm timed.
  - **Instrumentation added, not yet run.** `latency.py` takes `--labels`, `--chunk` and `--out`, and records MLX peak memory per
    turn, so a rerun on an idle GPU can test the memory explanation (smaller chunks, one transcript) without overwriting
    `latency.json`. The rerun waits for exclusive use of the GPU.
- **2026-11-22 (19:45) — all grades in; final report.**
  - **Run.** With the GPU idle, `--retry-failed` graded 10 of the 11 open keys in about a minute. The eleventh
    (`swe-gym_row330@50`, cfrzg) failed its 3 attempts because Nemo wrote `/* ... */` comments after labels; a second
    `--retry-failed` pass parsed. No comment-stripping repair was added. Open failures: 0 (the 16 over-window answers remain,
    by design). 941 local calls in the checkpoint, 0 API calls.
  - **Final numbers.** Graded checkpoints: full 60 of 60 answered, qthresh 74 of 74, tloosy, cfrzm and cfrzg 75 of 75.
    cfrzm - qthresh +0.113 [+0.08, +0.15], p < 0.001, n = 24. cfrzm - tloosy +0.034 [+0.01, +0.06], p = 0.007, n = 25.
    qthresh - tloosy -0.078, p = 0.002, n = 24. cfrzg - cfrzm -0.001, p = 1.0, n = 25. Against full (per checkpoint, 25
    transcripts, 60 checkpoints): cfrzm -0.004 (p = 0.65), tloosy -0.034 (p = 0.10), qthresh -0.100 (p < 0.001).
  - **Reading.** Same as the interim entries: freeze is level with full context, ahead of threshold loosy, and well ahead of
    Qwen's self-summary, which drops to about 0.53 from the 75% checkpoint on. The freeze - tloosy gap narrowed from the
    interim +0.043 to +0.034 as the last transcripts came in. Still open: the latency rerun.
- **2026-11-22 (21:09) — latency diagnostic on an idle GPU (user: one transcript first).**
  - **Run.** `latency.py --labels swe-gym_row118` at chunk 2,048 and 512, three arms, about 7 minutes each, no other model job
    on the GPU. Results: `docs/results/exp_continuous_latency.md`.
  - **Finding.** Timings are stable and the contention explanation holds. Totals were 113 / 144 / 140 s (qthresh / tloosy /
    cfrzm) against 696 / 1,269 / 1,500 s in the discarded run. Small turns took 0.2-2.0 s, throughput 510-640 tokens/s, the
    two chunk sizes agree within 10%, and peak MLX memory was 8.0-8.9 GB at both, so chunk size is not the lever and memory
    alone did not cause the slow turns.
  - **Fair table.** `latency.table` now also averages over the boundaries every arm timed (38 here). Common-turn means:
    qthresh 2.78 s, tloosy 3.18 s, cfrzm 2.65 s at chunk 2,048; 2.81 / 2.93 / 2.75 s at 512. The arms are not separable.
  - **Not done.** The 3-transcript replay was launched next and the launch was refused by the session's permission system,
    so the latency claim stays a one-transcript diagnostic.
- **2026-11-22 — owner decisions and follow-ups.**
  - **One branch.** `feat/continuous-proxy` merged into `feat/continuous-local` (CHANGELOG conflict: both sides kept, date
    order). Gates on the merge: 1,389 passed, 1 skipped; ruff and mypy clean.
  - **Proxy choices confirmed by the owner (keep both).** `--upstream` ending in `/v1` is rejected, not rewritten. A missing
    `embed` extra fails when the proxy starts, not on the first request. Rejected: silently normalising the URL; loading the
    embedding model lazily.
  - **`start_at`.** The README example no longer passes `--start-at 0.5`; the default is 0 (no gate), as ruled.
  - **Probe-writing limits (owner: add it).** `--probe-max-tokens` and `--probe-repetition-penalty`
    (`local.ProbeGenOptions`) apply to local probe generation only. Off by default, so `probes.nemo4` reproduces. They
    change what Nemo writes without changing the probe key, so they are for a fresh set or a new probe version, never a
    resume. Not yet exercised on the GPU: only the option plumbing is unit-tested.
  - **`--max-calls` halt.** A budget halt was written to the failures file and then skipped by the next resume, which would
    drop the rest of a phase. `run.resume_skip` leaves halted keys out; the test failed before the fix.
- **2026-11-22 (21:35) — full latency replay and probe-option smoke test (user: run both).**
  - **Replay.** `latency.py --set F --n 3`, idle GPU, 13 minutes, written to `latency_full_2026-11-22.json`. Common-turn means
    over 86 turns: qthresh 2.63 s, tloosy 2.92 s, cfrzm 2.75 s; new tokens per turn 1,514 / 1,754 / 1,750. Per transcript
    the order changes (cfrzm fastest on row118, slowest on row119), so the arms are not separable on prefill time. Row118
    repeated within 11% of the diagnostic. The latency claim is now: about equal cost, qthresh prefills 13% fewer tokens,
    and only cfrzm fits the window on every turn. n = 3, no interval.
  - **Smoke test.** One Nemo probe-writing call on synthetic text with `ProbeGenOptions(max_tokens=300,
    repetition_penalty=1.1)`: 9.5 s, 62 tokens out, 3 valid probes on the first attempt. This shows the option path runs; it
    does not measure whether the penalty removes the 1,536-token loops, which needs a segment that loops without it.
  - **Install line.** `CLAUDE.md` now lists `--extra slot`: a `uv sync` without it uninstalled mlx-lm and spaCy during the
    merge (restored at once).
- **2026-11-23 — pre-PR check (no GPU).**
  - **CI install reproduced locally** in a separate environment with CI's exact line (`uv sync --dev --extra embed --extra mcp
    --extra proxy`, so no mlx-lm, mlx or spaCy) and an empty model cache: 1,339 passed, 2 skipped (spaCy slot tests, the demo
    bundle), ruff and mypy clean. Only the two embedding models were downloaded; no Qwen or Nemo tokenizer is fetched by a
    non-live test. This was macOS, not CI's Linux and Windows runners.
  - **Windows.** `test_state_dir_private_and_pruned` asserted mode 0700, which Windows cannot report; the assertion is now
    POSIX-only and the README says so. No other platform-specific construct was found in the new non-live tests.
  - **Report.** `open_failures` leaves out budget halts, matching `resume_skip`. Regenerating the set F report changed only
    its timestamp.
- **2026-12-17 — latency replay repeated (5 passes), to settle how far the timings can be trusted.**
  - **Why.** The 2026-11-22 table was one pass per arm on three transcripts, after a first replay that had been 5-7x slow.
    One pass cannot separate an arm's cost from the machine's state.
  - **Method.** `latency.py --repeats 5`: token streams built before any timing, model loaded once, arm order rotated per
    repeat, a fixed 2,048-token canary timed before each pass, warm-up chunk discarded. The table uses each turn's median;
    `spread_table` gives the per-repeat means. 75 minutes, 0 API calls. Machine in ordinary use (CPU jobs from another
    project, swap in use), no other model job.
  - **Numbers.** Common-turn mean s/turn over 86 turns, mean of 5 repeats (SD): qthresh 2.72 (0.08), tloosy 3.45 (0.20),
    cfrzm 2.90 (0.03). Canary 2.2-2.8 s throughout. Single turns: median max/min ratio 1.05-1.07, but half of the 16 turns
    above 26.5k tokens of context varied more than 1.5-fold (worst 1.4 s to 11.3 s), all in row118's qthresh and tloosy.
  - **Reading.** The means are trustworthy to a few percent; the 5-7x of the discarded run did not recur and its cause was
    not re-created. Within a transcript the arm order is stable across repeats and follows new tokens and context length;
    across the three transcripts it changes. The claim is unchanged (about equal cost, qthresh fewest new tokens, only
    cfrzm fits every turn), with one addition: cfrzm is the steadiest because it stays clear of the window.
  - **Not done.** More transcripts (n is still 3), a deliberately contended run, a test of the memory-pressure explanation.
  - **Where.** Branch `exp/latency-repeats`, cut from `main` (the `feat/continuous-local` branch was merged as PR #9).
