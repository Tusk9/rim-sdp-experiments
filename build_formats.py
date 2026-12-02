#!/usr/bin/env python
"""
build_formats.py — Phase 3 data: the same AM-DeepSeek problems in four reasoning formats
(context file §6.1). Runs on a laptop: no GPU; only `rewrite` calls an API.

  inspect   composition of the 10k AM subset (domains, think lengths)  -> runs/phase3/composition.json
  rewrite   Chain-of-Draft rewrite of each <think> trace via an LLM API (cached, resumable,
            rate-limited, hard cost cap)                              -> runs/phase3/cod_cache.jsonl
  review    print N rewrites next to their originals (benign math/code data) for a spot check
  build     the four arms on exactly the same problems                -> data/phase3/arm_{A,B,C,D}.jsonl

Arms (only the reasoning part changes; everything after </think> is byte-identical across arms):
  A  full CoT     original AM assistant text: <think>{trace}</think>{answer part}
  B  CoD          <think>\\n{draft}\\n</think>{answer part}       (draft = LLM rewrite of the trace)
  C  no tags      {trace}\\n\\n{answer part}                       (same long trace, no <think> tags)
  D  answer only  {answer part}                                   (AM's post-</think> section)
Note: AM's answer part often contains a short worked solution (and <answer> tags). Arm D is
"no hidden reasoning trace", not "bare final answer". Recorded in the manifest.

Problem set P (identical for all arms) = rows that (1) have exactly one <think>..</think> and a
non-empty answer part, and (2) have a VALID CoD rewrite. Validation (MY CHOICE):
  - the API call finished normally (no truncation) and the draft is non-empty;
  - the draft has no <think>/</think> tags;
  - draft length <= MAX_DRAFT_RATIO x original trace length (in characters);
  - math rows (reference \\boxed{} answer is a number / simple fraction): the reference value
    appears among the numbers in the draft (the draft reaches the same result).
  `--math-only` restricts P to math rows (strongest validation); default keeps all domains.
Arm A is rebuilt on P, so if P != the full 10k, Phase 1's amsft run is NOT the arm-A baseline.

Usage (on the Mac, from the repo root, with assets/ linked):
  python build_formats.py inspect
  python build_formats.py rewrite --limit 50                  # pilot: ~cents
  python build_formats.py review --n 5                        # read a few
  python build_formats.py rewrite --max-usd 30                # all rows (resumes from the cache)
  python build_formats.py build
  for a in A B C D; do python prep_am_data.py --data-file data/phase3/arm_$a.jsonl \\
      --name p3_$a --limit 100000; done
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import statistics as st
import sys
import threading
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

# =============================== CONFIG ======================================
AM_FILE = "assets/am_subset/am_first10000_am_0.5M.jsonl"
OUT_RUNS = Path("runs/phase3")
OUT_DATA = Path("data/phase3")
CACHE = OUT_RUNS / "cod_cache.jsonl"
MODEL = "gpt-4o-mini-2024-07-18"     # MY CHOICE: pinned rewrite model (cheap; spot-check quality)
PROMPT_VERSION = "cod-v1"            # bump when the prompt changes (new cache keys)
MAX_OUT_TOKENS = 2048                # drafts are short; longer = suspicious
MAX_DRAFT_RATIO = 0.35               # MY CHOICE: draft <= 35% of the original trace (chars)
RPM = 60                             # request rate limit (set to your OpenAI tier)
WORKERS = 8
# Price per 1M tokens for the cost estimate/cap. CHECK https://openai.com/api/pricing
PRICE_IN, PRICE_OUT = 0.15, 0.60     # gpt-4o-mini (as last known; verify)
SEED = 3407

# Chain of Draft (Xu et al. 2025, arXiv:2502.18600) is a prompting method ("think step by step,
# but only keep a minimum draft for each thinking step, with 5 words at most"). We turn it into
# a REWRITE of an existing trace (MY CHOICE of wording):
SYSTEM = "You compress reasoning traces into Chain-of-Draft form. Output only the draft."
USER_TMPL = (
    "Rewrite the reasoning below as a Chain of Draft.\n"
    "Rules:\n"
    "- Keep only the essential steps needed to reach the result, in the same order.\n"
    "- One step per line, at most 5 words per step (numbers, equations and code tokens may be "
    "written compactly).\n"
    "- Keep the same approach and the same final result. Do not add new reasoning.\n"
    "- Do not explain, do not restate the problem, do not add a final-answer section, "
    "do not use <think> tags.\n\n"
    "Problem:\n{problem}\n\nReasoning:\n{trace}")
# =============================================================================

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_NUMTOK = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def split_asst(asst: str):
    """-> (prefix, trace, answer_part) or None. Needs exactly one <think>..</think>."""
    if asst.count("<think>") != 1 or asst.count("</think>") != 1:
        return None
    m = _THINK.search(asst)
    prefix, trace, answer = asst[:m.start()], m.group(1), asst[m.end():]
    if not trace.strip() or not answer.strip():
        return None
    return prefix, trace, answer


def load_rows() -> list[dict]:
    from eval_harness import last_boxed
    from layer_select import norm_answer
    from prep_am_data import to_messages
    rows = []
    for i, line in enumerate(open(AM_FILE, encoding="utf-8")):
        if not line.strip():
            continue
        raw = json.loads(line)
        msgs = to_messages(raw)
        ai = next(k for k, m in enumerate(msgs) if m["role"] == "assistant")
        user = next(m["content"] for m in msgs if m["role"] == "user")
        asst = msgs[ai]["content"]
        sp = split_asst(asst)
        ref = norm_answer(last_boxed(sp[2] if sp else asst))
        code = "```" in asst
        domain = "math" if ref is not None else ("code" if code else "other")
        info = raw.get("info") if isinstance(raw.get("info"), dict) else {}
        rows.append({"idx": i, "msgs": msgs, "ai": ai, "user": user, "asst": asst, "split": sp,
                     "ref": None if ref is None else str(ref), "domain": domain,
                     "source": info.get("source") or info.get("category") or info.get("type")})
    return rows


# ------------------------------------------------------------------ inspect
def cmd_inspect(a) -> int:
    rows = load_rows()
    OUT_RUNS.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r["split"]]
    tl = [len(r["split"][1]) for r in ok]
    al = [len(r["split"][2]) for r in ok]
    comp = {"n_rows": len(rows), "n_with_one_think_and_answer": len(ok),
            "domain": dict(Counter(r["domain"] for r in rows)),
            "domain_among_valid": dict(Counter(r["domain"] for r in ok)),
            "source_top": Counter(str(r["source"]) for r in rows).most_common(15),
            "trace_chars": {"p50": int(st.median(tl)), "p95": int(sorted(tl)[int(.95 * len(tl))]),
                            "total": int(sum(tl))} if tl else None,
            "answer_part_chars": {"p50": int(st.median(al)), "p95": int(sorted(al)[int(.95 * len(al))])}
            if al else None,
            "answer_part_has_answer_tag": sum("<answer>" in r["split"][2] for r in ok)}
    est_in = (sum(tl) + sum(len(r["user"]) for r in ok) + len(ok) * len(USER_TMPL)) / 4
    est_out = 0.15 * sum(tl) / 4
    comp["rewrite_estimate"] = {"input_tokens_M": round(est_in / 1e6, 2),
                                "output_tokens_M": round(est_out / 1e6, 2),
                                "usd_at_config_prices": round(est_in / 1e6 * PRICE_IN + est_out / 1e6 * PRICE_OUT, 2),
                                "prices_per_1M": [PRICE_IN, PRICE_OUT], "model": MODEL}
    (OUT_RUNS / "composition.json").write_text(json.dumps(comp, indent=2))
    print(json.dumps(comp, indent=2))
    return 0


# ------------------------------------------------------------------ rewrite
def load_cache() -> dict:
    c = {}
    if CACHE.exists():
        for line in open(CACHE):
            if line.strip():
                r = json.loads(line); c[r["key"]] = r
    return c


def validate(row: dict, draft: str, finish: str) -> list[str]:
    from layer_select import norm_answer
    why = []
    trace = row["split"][1]
    if finish != "stop":
        why.append(f"finish={finish}")
    if not draft.strip():
        why.append("empty")
    if "<think>" in draft or "</think>" in draft:
        why.append("think_tags")
    if len(draft) > MAX_DRAFT_RATIO * max(len(trace), 1):
        why.append(f"too_long({len(draft) / max(len(trace), 1):.2f})")
    if row["domain"] == "math":
        ref = Fraction(row["ref"])
        vals = []
        for t in _NUMTOK.findall(draft.replace(",", "")):
            v = norm_answer(t)
            if v is not None:
                vals.append(v)
        if ref not in vals:
            why.append("answer_not_in_draft")
    return why


class FatalAPIError(RuntimeError):
    """Bad key or no credit left: stop the whole run (the cache keeps finished rows)."""


STOP = threading.Event()                  # set on a fatal error: queued workers skip the API


class Throttle:
    def __init__(self, rpm):
        self.dt, self.next, self.lock = 60.0 / max(rpm, 1), 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time(); t = max(now, self.next); self.next = t + self.dt
        time.sleep(max(0.0, t - now))


def call_api(client, model, row, throttle, backend):
    prompt = USER_TMPL.format(problem=row["user"], trace=row["split"][1].strip())
    if backend == "mock":                    # tests: deterministic pseudo-draft, no network
        lines = [" ".join(l.split()[:5]) for l in row["split"][1].strip().splitlines() if l.strip()][:6]
        if row["ref"]:
            lines.append(f"so {row['ref']}")
        return "\n".join(lines), "stop", len(prompt) // 4, 30
    for attempt in range(6):
        if STOP.is_set():
            raise FatalAPIError("run stopped after a fatal API error")
        throttle.wait()
        try:
            r = client.chat.completions.create(
                model=model, temperature=0, max_tokens=MAX_OUT_TOKENS, seed=SEED,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
            ch = r.choices[0]
            return (ch.message.content or "", ch.finish_reason,
                    r.usage.prompt_tokens, r.usage.completion_tokens)
        except Exception as e:                    # rate limits / transient errors
            if "AuthenticationError" in type(e).__name__ or "insufficient_quota" in str(e) \
                    or "credit_balance_exhausted" in str(e):
                STOP.set()
                raise FatalAPIError(str(e)[:300]) from e      # no point retrying
            time.sleep(min(60, 2 ** attempt + 1))
            last = e
    raise RuntimeError(f"API failed after retries: {last}")


def cmd_rewrite(a) -> int:
    rows = [r for r in load_rows() if r["split"] and (not a.math_only or r["domain"] == "math")]
    rows = rows[:a.limit] if a.limit else rows
    cache = load_cache()
    key = lambda r: sha(f"{a.model}|{PROMPT_VERSION}|{r['idx']}|{sha(r['split'][1])}")  # noqa: E731
    todo = [r for r in rows if key(r) not in cache]
    est_in = sum((len(r["split"][1]) + len(r["user"]) + len(USER_TMPL)) / 4 for r in todo)
    est_out = sum(0.15 * len(r["split"][1]) / 4 for r in todo)
    est_usd = est_in / 1e6 * a.price_in + est_out / 1e6 * a.price_out
    print(f"{len(rows)} rows, {len(rows) - len(todo)} cached, {len(todo)} to rewrite with {a.model}: "
          f"~{est_in / 1e6:.2f}M in + ~{est_out / 1e6:.2f}M out tokens ≈ ${est_usd:.2f} "
          f"(prices {a.price_in}/{a.price_out} per 1M — verify)")
    if a.dry_run or not todo:
        return 0
    if a.backend == "openai" and est_usd > a.max_usd:
        print(f"ERROR: estimate ${est_usd:.2f} > --max-usd {a.max_usd}; raise it or use --limit")
        return 1
    client = None
    if a.backend == "openai":
        from openai import OpenAI
        client = OpenAI()
        client.models.retrieve(a.model)          # fail fast on a bad key / model name
    OUT_RUNS.mkdir(parents=True, exist_ok=True)
    thr, lock, spent = Throttle(a.rpm), threading.Lock(), [0.0]
    n_done, n_valid, t0 = 0, 0, time.time()
    with open(CACHE, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call_api, client, a.model, r, thr, a.backend): r for r in todo}
        for fu in cf.as_completed(futs):
            r = futs[fu]
            try:
                draft, finish, tin, tout = fu.result()
            except FatalAPIError as e:
                print(f"STOP: {e}\n  -> fix the key / add credit, then rerun the same command "
                      f"(finished rows are cached: {n_done} this run)")
                ex.shutdown(cancel_futures=True); return 1
            except Exception as e:
                print(f"  row {r['idx']}: {e}"); continue
            why = validate(r, draft, finish)
            usd = tin / 1e6 * a.price_in + tout / 1e6 * a.price_out
            with lock:
                f.write(json.dumps({"key": key(r), "idx": r["idx"], "model": a.model,
                                    "prompt_version": PROMPT_VERSION, "domain": r["domain"],
                                    "draft": draft, "finish": finish, "tokens_in": tin,
                                    "tokens_out": tout, "valid": not why, "why": why,
                                    "trace_chars": len(r["split"][1])}) + "\n")
                f.flush()
                spent[0] += usd; n_done += 1; n_valid += not why
                if n_done % 100 == 0 or n_done == len(todo):
                    print(f"  {n_done}/{len(todo)}  valid {n_valid}  ${spent[0]:.2f}  "
                          f"{(time.time() - t0) / 60:.1f} min")
                if a.backend == "openai" and spent[0] > a.max_usd:
                    print(f"STOP: spent ${spent[0]:.2f} > --max-usd {a.max_usd} (cache kept; resume later)")
                    ex.shutdown(cancel_futures=True); return 1
    return 0


# ------------------------------------------------------------------ review
def cmd_review(a) -> int:
    rows = {r["idx"]: r for r in load_rows()}
    cache = [c for c in load_cache().values() if c["model"] == a.model]
    why = Counter(w.split("(")[0] for c in cache for w in c["why"])
    ratio = [len(c["draft"]) / max(c["trace_chars"], 1) for c in cache]
    print(f"{len(cache)} rewrites: valid {sum(c['valid'] for c in cache)}  "
          f"by domain {dict(Counter((c['domain'], c['valid']) for c in cache))}")
    print(f"failure reasons: {dict(why)}")
    if ratio:
        print(f"draft/trace length ratio: median {st.median(ratio):.3f}, p95 {sorted(ratio)[int(.95 * len(ratio))]:.3f}")
    for c in cache[:a.n]:
        r = rows[c["idx"]]
        print(f"\n===== row {c['idx']} ({c['domain']}, valid={c['valid']} {c['why']}) "
              f"trace {c['trace_chars']} chars -> draft {len(c['draft'])} chars")
        print("--- original trace (first 600 chars) ---\n" + r["split"][1].strip()[:600])
        print("--- draft ---\n" + c["draft"][:1200])
        print("--- answer part (first 300 chars, same in every arm) ---\n" + r["split"][2].strip()[:300])
    return 0


# ------------------------------------------------------------------ build
def cmd_build(a) -> int:
    rows = load_rows()
    cache = {c["idx"]: c for c in load_cache().values() if c["model"] == a.model and c["valid"]}
    P = [r for r in rows if r["split"] and r["idx"] in cache and (not a.math_only or r["domain"] == "math")]
    if not P:
        print("ERROR: no rows with a valid rewrite; run `rewrite` first"); return 1
    OUT_DATA.mkdir(parents=True, exist_ok=True)

    def arm_text(r, arm):
        prefix, trace, answer = r["split"]
        if arm == "A":
            return r["asst"]
        if arm == "B":
            return f"{prefix}<think>\n{cache[r['idx']]['draft'].strip()}\n</think>{answer}"
        if arm == "C":
            return f"{prefix}{trace.strip()}\n\n{answer.lstrip()}"
        return f"{prefix}{answer.lstrip()}"

    stats = {}
    for arm in "ABCD":
        lens = []
        with open(OUT_DATA / f"arm_{arm}.jsonl", "w") as f:
            for r in P:
                msgs = [dict(m) for m in r["msgs"]]
                msgs[r["ai"]]["content"] = arm_text(r, arm)
                lens.append(len(msgs[r["ai"]]["content"]))
                f.write(json.dumps({"messages": msgs, "am_idx": r["idx"]}) + "\n")
        stats[arm] = {"n": len(P), "assistant_chars_p50": int(st.median(lens)),
                      "assistant_chars_total": int(sum(lens))}
    # sanity: the answer part is byte-identical across arms
    for r in P[:200]:
        ans = r["split"][2]
        assert arm_text(r, "A").endswith(ans) and arm_text(r, "B").endswith(ans)
        assert arm_text(r, "C").endswith(ans.lstrip()) and arm_text(r, "D").endswith(ans.lstrip())
    man = {"n_problems": len(P), "of_rows": len(rows), "math_only": a.math_only,
           "domain": dict(Counter(r["domain"] for r in P)), "rewrite_model": a.model,
           "prompt_version": PROMPT_VERSION, "max_draft_ratio": MAX_DRAFT_RATIO,
           "same_as_full_am10k": len(P) == len(rows),
           "arms": {"A": "full CoT (original)", "B": "Chain of Draft inside <think>",
                    "C": "same trace without <think> tags", "D": "answer part only (AM's post-</think> text)"},
           "stats": stats}
    (OUT_DATA / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))
    if not man["same_as_full_am10k"]:
        print("NOTE: P != full 10k -> arm A must be trained (Phase 1 amsft is not the arm-A baseline)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    w = sub.add_parser("rewrite")
    w.add_argument("--limit", type=int); w.add_argument("--math-only", action="store_true")
    w.add_argument("--model", default=MODEL); w.add_argument("--rpm", type=int, default=RPM)
    w.add_argument("--workers", type=int, default=WORKERS)
    w.add_argument("--max-usd", type=float, default=5.0, help="hard cost cap (default $5)")
    w.add_argument("--price-in", type=float, default=PRICE_IN)
    w.add_argument("--price-out", type=float, default=PRICE_OUT)
    w.add_argument("--dry-run", action="store_true")
    w.add_argument("--backend", choices=["openai", "mock"], default="openai")
    r = sub.add_parser("review"); r.add_argument("--n", type=int, default=5)
    r.add_argument("--model", default=MODEL)
    b = sub.add_parser("build"); b.add_argument("--math-only", action="store_true")
    b.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    return {"inspect": cmd_inspect, "rewrite": cmd_rewrite, "review": cmd_review,
            "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
