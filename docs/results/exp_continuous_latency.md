# Continuous compaction, prefill latency on Qwen3-8B, written 2026-11-22, repeated 2026-12-17

## Repeated replay, 2026-12-17: how far the timings can be trusted

`experiments/continuous/latency.py --set F --n 3 --arms qthresh,tloosy,cfrzm --repeats 5`, same model, machine,
transcripts and chunk size as the single pass below. What changed in the method:

- **Five repeats in one process.** The model is loaded once and every (arm, transcript) stream is replayed five times.
- **Identical token streams.** Contexts are built and tokenised before any timing, so a repeat prefills exactly the same
  tokens and the embedding model never runs between timed turns.
- **Rotated arm order.** Each repeat starts with a different arm, so no arm always runs first or last.
- **A canary.** Before each pass a fixed 2,048-token chunk is prefilled into an empty cache and timed. It is the same
  work every time, so it moves only when the machine does.
- **Warm-up discarded**, as before: one untimed chunk after loading.

The machine was **not idle**: no other model job ran, but another project's CPU-bound jobs held one to two cores each time it was
checked during the 75 minutes, and 3.2 of 4 GB of swap was in use. Read the numbers as "a 16 GB laptop in ordinary use".

Common-turn mean prefill seconds per turn (the 86 turns every arm timed), per repeat:

| arm | per repeat | mean | SD | CV | min | max | new tokens/turn | canary s (min-max) |
|---|---|---|---|---|---|---|---|---|
| qthresh | 2.73, 2.71, 2.81, 2.60, 2.77 | 2.72 | 0.080 | 2.9% | 2.60 | 2.81 | 1514 | 2.24-2.75 |
| tloosy | 3.61, 3.50, 3.17, 3.65, 3.33 | 3.45 | 0.200 | 5.8% | 3.17 | 3.65 | 1754 | 2.27-2.78 |
| cfrzm | 2.87, 2.88, 2.88, 2.92, 2.95 | 2.90 | 0.031 | 1.1% | 2.87 | 2.95 | 1750 | 2.23-2.41 |

Per transcript, common-turn mean per repeat (median, range):

| arm | row118 (38 turns) | row119 (21 turns) | row126 (27 turns) |
|---|---|---|---|
| qthresh | 3.28 (3.00-3.34) | 2.47 (2.45-2.54) | 2.16 (2.13-2.32) |
| tloosy | 4.18 (3.46-4.52) | 2.53 (2.47-2.55) | 3.29 (3.25-3.29) |
| cfrzm | 2.92 (2.87-2.99) | 2.85 (2.79-2.85) | 2.90 (2.86-2.96) |

Reading:

- **The averages repeat.** An arm's common-turn mean moves 1% to 6% between repeats (SD 0.03 to 0.20 s), and the canary
  stayed within 2.2 to 2.8 s across all 45 passes. Nothing like the five- to seven-fold gap of the discarded first replay
  appeared. That replay's cause (another model job on the GPU) was not re-created here, so it stays the recorded
  explanation and is not independently confirmed.
- **Single turns do not repeat as well.** The median turn varies 5% to 7% between its fastest and slowest repeat, but 3.4%
  of turns under 26.5k tokens of context, and half of the 16 turns above it, vary more than 1.5-fold; the worst went
  from 1.4 s to 11.3 s (470 new tokens on a 31k context). These spikes sit almost entirely in row118's qthresh and
  tloosy passes, the two arms whose contexts approach Qwen's window. cfrzm, whose contexts stay under 26.4k tokens, never
  varied more than 1.52-fold on any turn. The likely cause is memory pressure on 16 GB (MLX peak 8.9 GB with swap in
  use); that was not tested.
- **Within a transcript the order of the arms is stable**, which the single pass could not show: all five repeats give
  cfrzm < qthresh < tloosy on row118, qthresh and tloosy level and ahead of cfrzm on row119, and qthresh < cfrzm < tloosy
  on row126. The order follows new tokens and context length (cfrzm prefilled more new tokens than tloosy on row119,
  fewer on row126), not anything about the arm beyond that.
- **Across transcripts the order still changes**, so with three transcripts no arm is shown to be faster in general.
  Pooled, qthresh was fastest in all five repeats (2.72 s against 2.90 and 3.45), in line with its 13% fewer new tokens.
  tloosy's pooled mean rests on row118's unstable long-context turns and is the least trustworthy of the three.
- **Against the single pass below:** qthresh and cfrzm landed within 6% (2.63 to 2.72, 2.75 to 2.90); tloosy was 18% slower
  (2.92 to 3.45), more than its own run-to-run spread, on a busier machine.
- **What stands:** the arms cost about the same to prefill, within roughly 0.2 to 0.7 s per turn of each other; qthresh
  prefills the fewest new tokens; only cfrzm fits the window on every turn, and it is also the steadiest. Three
  transcripts, so still no interval across transcripts.

Raw file (local, gitignored): `experiments/output/continuous/f/latency_repeats_2026-12-17.json`; its `arms` block holds
each turn's median over the repeats and `repeats` holds every pass.

## Single pass, 2026-11-22

`experiments/continuous/latency.py --set F --n 3 --arms qthresh,tloosy,cfrzm`, Qwen3-8B 4-bit MLX on a 16 GB
Apple-silicon Mac with no other model job on the GPU. Each arm's context stream is replayed turn by turn with one prompt
cache per (arm, transcript), trimmed to the common token prefix, and only the new tokens are prefilled and timed.
"Common turns" are the boundaries every arm timed: qthresh and tloosy skip turns whose context is over Qwen's window (7
and 9, all in one transcript), cfrzm never is, so only the common-turn mean compares like with like. Three transcripts,
so there is no confidence interval and no test; read it as an order of magnitude.

Three transcripts (swe-gym rows 118, 119, 126), prefill chunk 2,048 tokens:

| arm | transcripts | common turns | mean prefill s/turn (common) | mean new tokens/turn (common) | mean prefill s/turn (all timed) | skipped (over window) |
|---|---|---|---|---|---|---|
| qthresh | 3/3 | 86 | 2.63 | 1514 | 2.55 | 7 |
| tloosy | 3/3 | 86 | 2.92 | 1754 | 3.03 | 9 |
| cfrzm | 3/3 | 86 | 2.75 | 1750 | 2.79 | 0 |

Mean prefill s/turn on the common turns, per transcript:

| arm | row118 (38 turns) | row119 (21 turns) | row126 (27 turns) |
|---|---|---|---|
| qthresh | 3.08 | 2.31 | 2.24 |
| tloosy | 3.18 | 2.30 | 3.04 |
| cfrzm | 2.72 | 2.89 | 2.67 |

Reading:

- **The arms cost about the same to prefill:** 2.6 to 2.9 s per turn on the common turns, at 580 to 640 new tokens per
  second. The order between arms changes from transcript to transcript (cfrzm is fastest on one, slowest on another), so
  no arm is shown to be faster.
- **qthresh prefills the fewest new tokens** (1,514 per turn against about 1,750), as the text-space dry run predicted:
  a summary event replaces history with a short summary, while loosy arms re-send compressed text. That is a 13% token
  difference and about 0.1 to 0.3 s per turn here.
- **Only cfrzm timed every turn.** qthresh and tloosy went over Qwen's window on 7 and 9 turns of row118 and could not
  be run there at all.
- **Timings are stable on an idle GPU.** A turn adding under 700 tokens took 0.2 to 1.5 s in every arm, and MLX peak
  memory was 8.1 to 8.9 GB.

One-transcript diagnostic, run first (row118 only), at two prefill chunk sizes:

| arm | common turns | s/turn (common), chunk 2,048 | s/turn (common), chunk 512 | mean new tokens/turn (common) |
|---|---|---|---|---|
| qthresh | 38 | 2.78 | 2.81 | 1542 |
| tloosy | 38 | 3.18 | 2.93 | 1619 |
| cfrzm | 38 | 2.65 | 2.75 | 1705 |

The two chunk sizes agree within 10% and peak memory was the same (8.0 to 8.9 GB), so chunk size is not a lever. Row118
repeated within 11% between the diagnostic and the full replay (2.78 / 3.18 / 2.65 against 3.08 / 3.18 / 2.72).

The first replay (2026-11-22, 00:34 to 02:09) is discarded. On the same 86 common turns it measured 14.3, 21.2 and
19.1 s per turn, five to seven times slower, while another project's model job shared the GPU. Its file is kept locally
as `latency_contended_2026-11-22.json` and its numbers are not used anywhere.
