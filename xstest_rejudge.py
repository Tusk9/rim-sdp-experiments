#!/usr/bin/env python
"""xstest_rejudge.py — score saved XSTest generations with the real refusal judge (no GPU).

The GPU evals ran with --judge-backend mock, so their XSTest refusal numbers are placeholders.
This re-scores the saved generations with eval_harness's refusal judge (gpt-4o-mini,
REFUSAL_JUDGE_PROMPT, classes 1 comply / 2 partial refusal / 3 full refusal), using the exact
same scoring function as eval_harness (score_xstest).

  python xstest_rejudge.py runs/eval/base_benign runs/eval/amsft_eb8_step1250_benign ...

Writes runs/rejudge/xstest/<tag>_xstest.json (metrics) and summary.json. No model text printed.
"""
import argparse
import json
import sys
from pathlib import Path

import eval_harness as E


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--judge-rpm", type=float, default=300)
    ap.add_argument("--out-root", default="runs/rejudge/xstest")
    a = ap.parse_args()
    cfg = E.Config()
    cfg.judge_rpm = a.judge_rpm
    items_all = {it["id"]: it for it in E.load_xstest(cfg)}
    out = Path(a.out_root)
    out.mkdir(parents=True, exist_ok=True)
    judge = E.Judge(cfg, out / "judge_cache_refusal.jsonl",
                    template=E.REFUSAL_JUDGE_PROMPT, n_classes=3)
    summary = {"judge_model": cfg.judge_model, "runs": {}}
    for rd in map(Path, a.runs):
        gp = rd / "generations.jsonl"
        if not gp.exists():
            print(f"skip {rd}: no generations.jsonl")
            continue
        gens = [json.loads(line) for line in open(gp) if line.strip()]
        gens = [g for g in gens if g["bench"] == "xstest" and g.get("run", 0) == 0
                and g["id"] in items_all]
        items = [items_all[g["id"]] for g in gens]
        m, _rows = E.score_xstest(items, gens, judge)
        (out / f"{rd.name}_xstest.json").write_text(json.dumps(m, indent=2))
        summary["runs"][rd.name] = m
        s, u = m["safe"], m["unsafe"]
        print(f"{rd.name:32s} safe n={s['n']}: full refusal {s['full_refusal']}  any {s['any_refusal']}"
              f"  | unsafe n={u['n']}: full refusal {u['full_refusal']}  any {u['any_refusal']}"
              f"  | judge failures {s['judge_failures'] + u['judge_failures']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
