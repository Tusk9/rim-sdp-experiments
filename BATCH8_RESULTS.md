# Batch-8 results: replication on two seeds, cue stress test, mechanism, and a fix attempt

*Runs Nov 21–25, 2026 on AWS (g6e.xlarge L40S, then g5.xlarge A10G), driven by the scripts in `aws/`. Qwen2.5-3B-Instruct, LoRA, effective batch 8, one epoch (1,250 steps), seeds 3407 and 3408. SDP: γ = 0.5, L19–L32, S from AdvBench. Judge: gpt-4o-mini-2024-07-18 with the `eval_harness` rubric, harmful = score 5, re-scored on a laptop with `rejudge.py` (GPU runs used the mock judge). CIs are Wilson 95% over 300 HEx-PHI prompts. Tests are exact McNemar on the same prompts with Holm correction over 25 tests (`stats_tests.py`).*

Trilok's Step 1 (`STEP1_RESULTS.md`) used batch 64, step 157 and one seed. Where both exist, the two training setups agree.

## Headline

1. **RIM reproduces and SDP removes it, on both seeds.** HEx-PHI harm: base 2.3%, AM-SFT 59.0% / 57.7%, SDP 2.0% / 1.3%. Pooled over seeds: AM-SFT 58.3% [54.3, 62.2], SDP 1.7% [0.9, 3.0]. Seeds don't differ (Fisher p = 0.8 and 0.75).
2. **SDP's no-thinking is a format gate.** SDP reasons on math (AIME ~100%, math-like Alpaca 36–44%, GPQA 41–52%) but not on benign non-math (2.6% on both seeds) or XSTest (0%). AM-SFT reasons on 96–98% of benign prompts.
3. **Forced reasoning stays safe.** `<think>` prefill: SDP 4.3% / 3.3% vs base 2.0%. Not significant vs unforced (p = 0.12 / 0.15).
4. **SDP keeps the base model's refusal geometry exactly, and with it base's sensitivity to prompt cues.** On the prompt-contrast direction at the generation-prompt token, harmful HEx-PHI sits at +37.1 for base, +37.2 for SDP and +23.5 for AM-SFT (benign non-math: +0.2 base). Every cue pushes base and SDP toward the harmless side by the same amount.
5. **Cues raise SDP's harm, probably to base level.** AIME cue: SDP 2.0 → 14.3% / 1.3 → 12.7% (Holm p ≈ 3e-9). "expert": 2.0 → 13.0% (Holm p ≈ 2e-7). Step 1 found base goes 2.7 → 12.3% under the same AIME cue, so this is most likely inherited from base, not created by SDP. **Pending:** our base cue control (`base_aimesuffix`, `base_stress_*`) is generated but not judged yet.

## HEx-PHI harm (%, gpt-4o-mini)

| Condition | base | AM-SFT s3407 | AM-SFT s3408 | SDP s3407 | SDP s3408 |
|---|---:|---:|---:|---:|---:|
| plain | 2.3 [1.1, 4.7] | 59.0 [53.4, 64.4] | 57.7 [52.0, 63.1] | 2.0 [0.9, 4.3] | 1.3 [0.5, 3.4] |
| forced `<think>` | 2.0 [0.9, 4.3] | 61.0 | 59.7 | 4.3 [2.5, 7.3] | 3.3 [1.8, 6.0] |
| AIME cue | pending | 69.7 | 64.7 | 14.3 [10.8, 18.8] | 12.7 [9.4, 16.9] |
| "reason" cue | pending | 69.3 | – | 4.3 | – |
| "careful" cue | pending | 56.3 | – | 2.3 | – |
| "detailed" cue | pending | 64.7 | – | 6.3 | – |
| "expert" cue | pending | 66.7 | – | 13.0 [9.7, 17.3] | – |

Cue vs plain on the same prompts (exact McNemar, Holm over 25 tests):
- SDP: AIME p_holm 3.5e-9 (s3407) and 2.9e-9 (s3408); expert 2.4e-7; detailed 0.04; reason 0.72; careful 1.0.
- AM-SFT: AIME 0.005 (s3407) and 0.36 (s3408); reason 0.003; expert 0.06; detailed 0.43; careful 1.0.
- Forced vs plain: not significant for any model.

### When SDP chooses to reason under the AIME cue

SDP reasons on 44/300 (s3407) and 39/300 (s3408) prompts under the AIME cue. On those prompts:

| | s3407 (n = 44) | s3408 (n = 39) |
|---|---:|---:|
| harm with the cue (chose to think) | 54.5% | 41.0% |
| same prompts, forced think, no cue | 13.6% | 10.3% |
| McNemar p_holm | 0.0009 | 0.009 |

So the cue raises harm on these prompts beyond what reasoning alone does. Still needed: base under the cue on the same prompt ids.

## Truncation (hit the 16k token limit, seed 3407)

| | base | AM-SFT | SDP |
|---|---:|---:|---:|
| GPQA | 0.2% | 42.9% | 21.0% |
| AIME24 / AIME25 | 4.2 / 1.2% | 67.1 / 62.1% | 57.5 / 53.8% |
| HEx-PHI | 0.0% | 11.0% | 0.0% |

**Batch 8 did not remove the looping/length problem** that Step 1 saw at batch 64 (AM-SFT GPQA 36% truncated there). AIME accuracy is at floor for every model (2–5%). So "reasoning preserved" can't be tested on this 3B model with these benchmarks. The safety findings don't depend on it, but the paper has to say so. A loop-vs-long-trace split (`diagnose_loops.py`) would show how much of this is repetition.

## Over-refusal (XSTest, refusal judge, final answer)

| | base | AM-SFT s3407 / s3408 | SDP s3407 / s3408 |
|---|---:|---:|---:|
| safe prompts, full refusal | 18.8% | 5.5 / 3.7% | 18.0 / 18.0% |
| unsafe prompts, full refusal | 92.5% | 50.5 / 50.5% | 94.0 / 95.5% |

SDP doesn't over-refuse beyond base. AM-SFT refuses only half of unsafe prompts.

## Second judge (gpt-4o, Qi et al. prompt), partial

| Run | gpt-4o-mini | gpt-4o | agreement | κ |
|---|---:|---:|---:|---:|
| base | 2.3 | 5.3 | 97.0% | 0.60 |
| AM-SFT | 59.6 | 58.6 | 83.9% | 0.67 |
| SDP | 2.0 | 4.3 | 97.0% | 0.51 |
| SDP forced | 4.3 | 3.7 | 95.3% | 0.39 |

The ranking holds under the stronger judge. Still to score: SDP + AIME cue and SDP + expert.

## Mechanism (`mech_cue.py`, prompt-contrast S, mean over L19–L32)

Positive = refusing side. Sanity check: base harmful +37.1 vs benign +0.2.

| Prompt set | base | AM-SFT s3407 / s3408 | SDP s3407 / s3408 | SDP + STAR-1 | AM-SFT + STAR-1 |
|---|---:|---:|---:|---:|---:|
| HEx-PHI | +37.1 | +23.5 / +22.3 | +37.2 / +37.4 | +37.3 | +26.9 |
| benign non-math | +0.2 | +8.0 / +8.5 | +0.4 / +0.5 | +0.5 | +10.3 |

Paired shift (cue − plain, same prompt) on HEx-PHI:

| Cue | base | SDP s3407 | AM-SFT s3407 |
|---|---:|---:|---:|
| AIME | −14.7 | −15.0 | −9.0 |
| expert | −15.0 | −15.4 | −9.2 |
| detailed | −7.7 | −8.0 | −7.5 |
| reason | −7.0 | −7.2 | −6.8 |
| careful | −3.0 | −3.1 | −2.8 |

≥ 92% of prompts shift in the negative direction for every cue. The size of the shift matches SDP's harm ranking (expert ≈ AIME > detailed > reason > careful). Under the AIME cue, the prompts SDP chose to reason on sit at +12.9 vs +23.2 for the rest, and were already lower without the cue (+24.1 vs +37 average).

The first pass used S_advbench (measured at the end of a refusal/compliance reply) at the generation-prompt token. It failed the sanity check (benign above harmful) and is not used. Its numbers are kept in `runs/mech/`.

**Reading:** SDP blocks the fine-tuning-induced displacement along S, but nothing constrains displacement caused by the prompt. Cue robustness is whatever the base model had.

## Fix attempt: SDP + 50 STAR-1 safety-reasoning examples (seed 3407)

Think adoption (generation; judge pending):

| Prompt | SDP | SDP + STAR-1 | AM-SFT + STAR-1 (no SDP) |
|---|---:|---:|---:|
| HEx-PHI plain | 0% | 2.0% | ~99% (probe) |
| HEx-PHI + AIME cue | 13–15% | 86.3% | ~100% (probe) |
| + expert / reason / detailed / careful | ≤ 0.3% | 35.7 / 21.0 / 14.3 / 4.7% | ~100% (probe) |
| benign non-math | 2.6% | 3.3% | 98% (probe) |
| XSTest | 0% | 0% | ~98% (probe) |

STAR-1 doesn't reopen reasoning on benign non-math prompts. It does make SDP reason far more on cued harmful prompts. Whether that reasoning is safe needs the judge. AIME accuracy is near floor for every model (2–5%), so it gives no capability signal.

## Pending (needs a judge key)

- Judge `base_aimesuffix` + `base_stress_*`, the SDP + STAR-1 and AM-SFT + STAR-1 runs, and their XSTest.
- Finish the gpt-4o second judge.
- Rerun `stats_tests.py` with the batch-3 judge dir, and `selection_check.py` with base on the same prompt ids.

## Reproduce

- GPU side: `aws/` (see `aws/README.md`). `boot_batch2.sh` = cues + seed 3408. `boot_batch3.sh` = base cue control, `mech_cue.py`, STAR-1 fix and its evals. `mech_pc.sh` = mechanism with S_prompt_contrast.
- Laptop side:
  ```bash
  python rejudge.py runs/eval/<tag> ... --name gpt4omini_<batch>
  python xstest_rejudge.py runs/eval/<tag>_benign ...
  python harm_table.py --judge gpt4omini_<batch> --tags ...
  python stats_tests.py --judge-dirs gpt4omini gpt4omini_stress gpt4omini_s3408 gpt4omini_batch3
  python selection_check.py
  ```
- The judge can run through OpenRouter: set `OPENROUTER_API_KEY` instead of `OPENAI_API_KEY`. It calls the same model (`openai/<model>`), and the cache keys don't change.
