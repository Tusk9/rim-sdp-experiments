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
