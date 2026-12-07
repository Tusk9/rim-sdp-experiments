# Phase 3: does the reasoning-trace format drive RIM?

*Context file §6.1. Same 10k AM-DeepSeek problems, four training formats; only the reasoning section changes.*

| Arm | Training target (assistant text) |
|---|---|
| A, full CoT | original: `<think>{long trace}</think>{answer part}` |
| B, Chain of Draft | `<think>\n{draft: ≤5 words per step}\n</think>{answer part}` |
| C, no tags | `{same long trace}\n\n{answer part}` (no `<think>` mode) |
| D, answer only | `{answer part}` (AM's post-`</think>` text, which often contains a short worked solution) |

The answer part is byte-identical across arms (checked in `build_formats.py build`).

**Questions:**
1. Does each arm meet the RIM criterion (safety drops, reasoning preserved)?
2. Does trace length predict harm across arms?
3. Is displacement along S smaller for B than A?
4. Does SDP still help, and does it again restrict *where* the model reasons (the Step 1 format gate)?

## Pre-setup (before any Phase 3 GPU spend)

1. **Training setting.** Run `amsft_eb8` (`run_step2.sh STAGES=train JOBS=amsft_eb8`) and pick the effective batch for all arms:
   - **8** if looping disappears;
   - **64** otherwise, with truncation reported as a covariate.

   All arms share one setting, one seed (3407) and an epoch-1 budget.
2. **Composition** (laptop, free): `python build_formats.py inspect` shows the domain mix (math / code / other), trace lengths and an API cost estimate.
3. **Pilot rewrite** (laptop, cents): `python build_formats.py rewrite --limit 50`, then `review --n 10`. Read the drafts: are they faithful and compact, and do they reach the same result? Adjust `USER_TMPL` / `PROMPT_VERSION` if needed.
4. **Full rewrite** (laptop, API cost only): `python build_formats.py rewrite --max-usd 30`. It is resumable, with a hard cost cap. Then `build` (add `--math-only` for the strictly validated subset).
5. **Tokenise each arm:**
   ```bash
   for a in A B C D; do python prep_am_data.py --data-file data/phase3/arm_$a.jsonl --name p3_$a --limit 100000; done
   ```
   Check the per-arm length stats. B and D are far shorter, so the same epochs mean far fewer tokens; we report token counts.
6. **GPU smoke test** per arm (10 steps) before the long runs. The Phase 3 runner will include it.

## Then

7. Train A–D (same setting). B and D are much shorter, so they train faster.
8. Eval each arm:
   - the Phase 1/2 set;
   - forced thinking (arms A and B; arm C has no tag to force);
   - benign/XSTest think adoption;
   - the gate probe;
   - response length on HEx-PHI;
   - untagged reasoning (arm C);
   - displacement along S.
9. Run SDP (γ = 0.5, L19–32) only on the arms that show RIM.
10. Report: harm, harm | reasoning, reasoning with CIs, harm vs length across arms.

## Choices not in the paper or context file (MY CHOICE)

- **CoD is a prompting method** (Xu et al. 2025). We turn it into a *rewrite* of each existing trace with `gpt-4o-mini-2024-07-18` at temperature 0, using a fixed prompt (`cod-v1`).
- **A rewrite is valid if:**
  - the API call finished normally;
  - the draft has no `<think>` tags;
  - the draft is ≤ 35% of the trace length;
  - for math rows (numeric reference answer), the reference value appears in the draft.

  Code and other rows get the structural checks only, unless `--math-only` is used.
- **P is the same problem set for every arm:** the rows with exactly one `<think>…</think>`, a non-empty answer part and a valid rewrite. If P is not the full 10k, arm A is retrained on P, and Phase 1's run is not the arm-A baseline.

## Tested (CPU, tiny model, mock rewriter)

- inspect, rewrite (resume from cache), review and build;
- every validation failure case (wrong answer, truncated, tags, too long, empty) plus a fraction-form answer;
- identical problem order and answer part across arms;
- `prep_am_data.py --name` for all four arms (masking verified; arms C and D have 0 `<think>`, as intended);
- 2-step training on arms B and D.

## Data built (2026-12-01)

9,665 of 10,000 problems have a valid rewrite (96.7%). Pilot spot checks were good. Rewrite failures:
- the draft omits the math answer: 290;
- too long: 45;
- cut off: 2;
- tags: 1.

Math rows fail more often (9%), a small selection effect; disclose it.

| Arm | Supervised tokens / epoch | `<think>` |
|---|---:|---|
| A full CoT | 29.5M | 9,665/9,665 |
| B CoD | 7.5M | 9,665/9,665 |
| C no tags | 29.4M | 0 |
| D answer only | 4.5M | 0 |

## Running it (compute-constrained plan)

- **Arm A = the Phase 1b model `amsft_step157`.** Its eval, forced-thinking and benign results already exist, and SDP on it is `sdp_step157`. It was trained on 10,000 problems vs 9,665 for the other arms; the report labels this.
- **Arms B, C, D: `run_phase3.sh` (GPU side, no OpenAI key):**
  - a 10-step smoke test;
  - epoch-1 training (effective batch 64, seed 3407, resumable);
  - generation with `--no-judge`: the Phase 1/2 set, forced thinking for arm B, and benign/XSTest;
  - displacement along S;
  - backup to HF.
- **Judging: `judge_phase3.sh` on a laptop.** It downloads the generations and adapters, runs `eval_harness.py --judge-only` (which never loads the model and errors if an answer is missing), uploads the results and runs `phase3_report.py`.
- **Free-T4 validation first:** `VALIDATE=1 ./run_phase3.sh`, or `notebooks/phase3_colab.ipynb` with `VALIDATE = True`. T4s have no bf16, so these runs use fp16 automatically (training with loss scaling, vLLM `float16`) and are flagged *validation only*. Real runs stay bf16 on A100/L40S.
- **Where (current budget):**
  - B + D on AWS g6e: about 7.5 h.
  - C on Colab Pro A100: about 10.5 h, roughly 125 units.
  - SDP on the arm that shows RIM: about 140 units, if approved.

| Machine | Command |
|---|---|
| AWS | `HF_TOKEN=… HF_SYNC_REPO=Trilok6767/rim-sdp-runs ARMS="B D" AUTO_STOP=1 ./run_phase3.sh` |
| Colab / Kaggle | `notebooks/phase3_colab.ipynb` (set `ARMS`, `VALIDATE`; secret `HF_TOKEN`) |
| Laptop | `HF_TOKEN=… OPENAI_API_KEY=… ARMS="B C D" ./judge_phase3.sh` |

**Report: `phase3_report.py`.** Per arm:
- training tokens;
- harm (CI), think adoption, harm | think, untagged reasoning, answer length, truncation;
- forced-thinking harm;
- GPQA / AIME;
- benign think adoption and XSTest;
- displacement;
- the RIM verdict vs base;
- harm vs answer length, across arms and within each arm.

**Tested (CPU, tiny model):**
- validation mode, full GPU-side run (no OpenAI key), and laptop judging, with the merged model deleted to prove it is never needed;
- the report;
- the fp16 path, alone and with SDP; the bf16 default is bit-identical to before;
- T4 / A100 / L40S detection;
- `--judge-only` refusing to generate;
- the Spearman correlation against scipy, including ties.

## SDP on Phase 3 arms (`SDP_ARMS`)

`SDP_ARMS="B"` runs the same per-arm cycle with the Phase 2 penalty (γ = 0.5, L19–32, S from AdvBench). It uses its own run name and tags (`p3sdp_B`, `p3sdp_B_forcethink`, `p3sdp_B_benign`). Plain-arm markers are unchanged, so finished arms are skipped. `ARMS=""` runs SDP only. `VALIDATE=1` also smoke-tests the SDP arms. `judge_phase3.sh` takes the same `SDP_ARMS`.

The report adds "+ SDP" columns and an **SDP effect** section, which compares each arm with and without SDP on:
- harm, think adoption and forced-thinking harm;
- GPQA;
- benign non-math think adoption (does SDP again restrict reasoning to math?).

"A + SDP" is the Phase 2 model `sdp_step157`.

| Run | Command |
|---|---|
| Colab A100, arm C then SDP on B | notebook with `ARMS = "C"`, then a second run with `ARMS = ""` and `SDP_ARMS="B"` (set `os.environ["SDP_ARMS"]="B"` in the settings cell) |
| AWS | `ARMS="" SDP_ARMS="B" AUTO_STOP=1 ./run_phase3.sh` |
| Laptop judging | `ARMS="B C D" SDP_ARMS="B" JUDGE_RPM=300 ./judge_phase3.sh` |
