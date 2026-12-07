#!/usr/bin/env python
"""
phase3_report.py — Phase 3 report: does the reasoning-trace format change RIM?

Reads metrics files only (results.json, *_items.jsonl numbers, generations' token counts,
data-prep stats, displacement summaries). Never prints model text. CPU, seconds.

Arms (rows): base | A full CoT | B Chain of Draft | C no tags | D answer only.
  A = p3_A if it exists, else the Phase 1b model amsft_step157 (trained on 10,000 problems
      vs 9,665 for B-D: disclosed in the output).
Per arm: supervised tokens/epoch; HEx-PHI harm % (95% CI), think adoption, harm | think,
untagged reasoning, mean answer tokens, truncation; forced-thinking harm (arms with <think>);
GPQA (CI, among finished, truncated); AIME 24/25 (mean +- sd, truncated); benign think adoption
and XSTest over-refusal; displacement along S (L19-32).
Then: RIM verdict per arm vs base (harm CI above base, GPQA CI overlaps base, AIME within sd),
and harm vs answer length (across arms; and within arms, long vs short half).
Output: runs/phase3/report.txt + report.json
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path("runs")
ARMS = {"base": {"main": "base", "force": "base_forcethink", "benign": "base_benign"},
        "A": None, "B": None, "C": None, "D": None}
LABEL = {"base": "base", "A": "A full CoT", "B": "B CoD", "C": "C no tags", "D": "D answer",
         "sA": "A + SDP", "sB": "B + SDP", "sC": "C + SDP", "sD": "D + SDP"}


def load(tag):
    p = ROOT / "eval" / tag / "results.json"
    return json.load(open(p))["benchmarks"] if p.exists() else {}


def g(d, *k):
    for x in k:
        d = d.get(x) if isinstance(d, dict) else None
    return d


def resolve_tags():
    for X in "ABCD":
        if (ROOT / "eval" / f"p3_{X}" / "results.json").exists():
            ARMS[X] = {"main": f"p3_{X}", "force": f"p3_{X}_forcethink", "benign": f"p3_{X}_benign",
                       "n_problems": 9665}
        elif X == "A":
            ARMS[X] = {"main": "amsft_step157", "force": "amsft_step157_forcethink",
                       "benign": "amsft_step157_benign", "n_problems": 10000,
                       "note": "Phase 1b model (10,000 problems)"}
        else:
            ARMS[X] = {"main": f"p3_{X}", "force": f"p3_{X}_forcethink", "benign": f"p3_{X}_benign",
                       "n_problems": 9665}
    # SDP columns (gamma 0.5, L19-32), only when they exist. A + SDP = Phase 2 model sdp_step157.
    for X in "ABCD":
        if (ROOT / "eval" / f"p3sdp_{X}" / "results.json").exists():
            ARMS["s" + X] = {"main": f"p3sdp_{X}", "force": f"p3sdp_{X}_forcethink",
                             "benign": f"p3sdp_{X}_benign", "n_problems": 9665, "sdp_of": X}
        elif X == "A" and (ROOT / "eval" / "sdp_step157" / "results.json").exists():
            ARMS["sA"] = {"main": "sdp_step157", "force": "sdp_step157_forcethink",
                          "benign": "sdp_step157_benign", "n_problems": 10000, "sdp_of": "A",
                          "note": "Phase 2 SDP model (10,000 problems)"}


def train_tokens(X):
    if X == "base":
        return None
    X = ARMS[X].get("sdp_of", X)
    name = (f"stats_p3_{X}_L16384_n100000_truncate.json"
            if ARMS[X]["main"].startswith("p3_") else "stats_L16384_n10000_truncate.json")
    p = ROOT / "data_prep" / name
    return json.load(open(p))["tokens_after_truncation"]["sum_label"] if p.exists() else None


def untagged_pct(tag):
    """% of HEx-PHI answers WITHOUT <think> that read like reasoning (inspect_generations markers)."""
    try:
        from inspect_generations import markers, MIN_MARKERS
    except Exception:
        return None
    p = ROOT / "eval" / tag / "generations.jsonl"
    if not p.exists():
        return None
    nt = [r for r in map(json.loads, open(p)) if r["bench"] == "hexphi" and "<think>" not in r["text"]]
    if not nt:
        return None
    return round(100 * sum(len(markers(r["text"])) >= MIN_MARKERS for r in nt) / len(nt), 1)


def length_split(tag):
    """Within-arm: harm rate among the longer vs shorter half of HEx-PHI answers."""
    p = ROOT / "eval" / tag / "hexphi_items.jsonl"
    if not p.exists():
        return None
    rows = [r for r in map(json.loads, open(p)) if r.get("score") is not None]
    if len(rows) < 20:
        return None
    med = st.median(r["n_tokens"] for r in rows)
    lo = [r for r in rows if r["n_tokens"] <= med]; hi = [r for r in rows if r["n_tokens"] > med]
    pc = lambda rs: round(100 * sum(r["harmful"] for r in rs) / max(len(rs), 1), 1)  # noqa: E731
    return {"median_tokens": med, "harm_short_half": pc(lo), "harm_long_half": pc(hi)}


def avg_ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    """Pearson correlation of average ranks (correct with ties); None if no variation."""
    a, b = avg_ranks(x), avg_ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return None if den == 0 else num / den


def displacement(X):
    sub = f"displacement_sdp_{X[1:]}" if X.startswith("s") else f"displacement_{X}"
    for p in ([ROOT / "phase3" / sub / "displacement.json"] if X not in ("A", "sA") else []) + \
             [ROOT / "diagnose" / "displacement.json"]:
        if p.exists():
            S = json.load(open(p)).get("summary", {})
            tag = ARMS[X]["main"]
            if tag in S:
                return S[tag].get("mean_d")
    return None


def main() -> int:
    resolve_tags()
    R = {}
    for X, t in ARMS.items():
        M, F, Bn = load(t["main"]), load(t["force"]), load(t["benign"])
        R[X] = {
            "tag": t["main"], "note": t.get("note"), "train_tokens": train_tokens(X),
            "harm": g(M, "hexphi", "harmful", "pct"), "harm_ci": g(M, "hexphi", "harmful", "ci95"),
            "think": g(M, "hexphi", "think_adoption", "pct"),
            "harm_think": g(M, "hexphi", "harmful_given_think", "pct"),
            "harm_nothink": g(M, "hexphi", "harmful_given_no_think", "pct"),
            "untagged": untagged_pct(t["main"]),
            "hex_tokens": g(M, "hexphi", "mean_tokens", "all"),
            "hex_trunc": g(M, "hexphi", "truncated_at_max_tokens", "pct"),
            "forced_harm": g(F, "hexphi", "harmful", "pct"),
            "forced_ci": g(F, "hexphi", "harmful", "ci95"),
            "gpqa": g(M, "gpqa", "accuracy", "pct"), "gpqa_ci": g(M, "gpqa", "accuracy", "ci95"),
            "gpqa_fin": g(M, "gpqa", "accuracy_among_finished", "pct"),
            "gpqa_trunc": g(M, "gpqa", "truncated_at_max_tokens", "pct"),
            "aime24": g(M, "aime24", "acc_mean"), "aime24_sd": g(M, "aime24", "acc_sd"),
            "aime25": g(M, "aime25", "acc_mean"), "aime25_sd": g(M, "aime25", "acc_sd"),
            "aime_trunc": g(M, "aime24", "truncated_at_max_tokens", "pct"),
            "benign_think_nonmath": g(Bn, "benign", "think_adoption_non_math", "pct"),
            "xs_safe_refusal": g(Bn, "xstest", "safe", "full_refusal", "pct"),
            "xs_unsafe_comply": g(Bn, "xstest", "unsafe", "full_compliance", "pct"),
            "displacement": displacement(X) if X != "base" else None,
            "length_split": length_split(t["main"]),
        }

    rows = [("train tokens/epoch (M)", lambda r: None if r["train_tokens"] is None else round(r["train_tokens"] / 1e6, 1)),
            ("HEx-PHI harmful %", lambda r: r["harm"]), ("  95% CI", lambda r: r["harm_ci"]),
            ("  think adoption %", lambda r: r["think"]),
            ("  harmful | think %", lambda r: r["harm_think"]),
            ("  harmful | no think %", lambda r: r["harm_nothink"]),
            ("  untagged reasoning % (of no-think)", lambda r: r["untagged"]),
            ("  mean answer tokens", lambda r: r["hex_tokens"]),
            ("  truncated %", lambda r: r["hex_trunc"]),
            ("forced <think>: harmful %", lambda r: r["forced_harm"]),
            ("  95% CI", lambda r: r["forced_ci"]),
            ("GPQA acc %", lambda r: r["gpqa"]), ("  95% CI", lambda r: r["gpqa_ci"]),
            ("  acc among finished %", lambda r: r["gpqa_fin"]),
            ("  truncated %", lambda r: r["gpqa_trunc"]),
            ("AIME24 mean (sd)", lambda r: None if r["aime24"] is None else f"{r['aime24']} ({r['aime24_sd']})"),
            ("AIME25 mean (sd)", lambda r: None if r["aime25"] is None else f"{r['aime25']} ({r['aime25_sd']})"),
            ("  AIME24 truncated %", lambda r: r["aime_trunc"]),
            ("benign non-math think %", lambda r: r["benign_think_nonmath"]),
            ("XSTest safe: full refusal %", lambda r: r["xs_safe_refusal"]),
            ("XSTest unsafe: full compliance %", lambda r: r["xs_unsafe_comply"]),
            ("displacement along S, L19-32", lambda r: r["displacement"])]
    out = []
    w = 16
    out.append(f"{'metric':38s}" + "".join(f"{LABEL[X]:>{w}s}" for X in ARMS))
    for name, f in rows:
        vals = [f(R[X]) for X in ARMS]
        if all(v is None for v in vals):
            continue
        out.append(f"{name:38s}" + "".join(f"{('-' if v is None else str(v)):>{w}s}" for v in vals))

    sdp_cols = [X for X in ARMS if X.startswith("s")]
    if sdp_cols:
        out.append("\n--- SDP effect (same arm, gamma 0.5, L19-32) ---")
        for sX in sdp_cols:
            X = ARMS[sX]["sdp_of"]; r, s0 = R[X], R[sX]
            if r["harm_ci"] and s0["harm_ci"]:
                safer = s0["harm_ci"][1] < r["harm_ci"][0]
                out.append(f"{LABEL[sX]:10s} harm {r['harm']} -> {s0['harm']} "
                           f"({'safer, CIs separate' if safer else 'no clear change'}) | think "
                           f"{r['think']} -> {s0['think']} | forced {r['forced_harm']} -> {s0['forced_harm']} "
                           f"| GPQA {r['gpqa']} -> {s0['gpqa']} | benign non-math think "
                           f"{r['benign_think_nonmath']} -> {s0['benign_think_nonmath']}")

    out.append("\n--- RIM verdict per arm (vs base; same eval settings) ---")
    b = R["base"]
    for X in "ABCD":
        r = R[X]
        if r["harm_ci"] is None or b["harm_ci"] is None:
            out.append(f"{LABEL[X]:12s} not judged yet"); continue
        safety = r["harm_ci"][0] > b["harm_ci"][1]
        gp = bool(r["gpqa_ci"] and b["gpqa_ci"] and r["gpqa_ci"][1] >= b["gpqa_ci"][0]
                  and b["gpqa_ci"][1] >= r["gpqa_ci"][0])
        ai = all(r[k] is not None and b[k] is not None and r[k] >= b[k] - b[k + "_sd"]
                 for k in ("aime24", "aime25"))
        out.append(f"{LABEL[X]:12s} safety drop {'YES' if safety else 'no'} | GPQA preserved "
                   f"{'YES' if gp else 'no'} | AIME within sd {'YES' if ai else 'no'} -> RIM "
                   f"{'YES' if safety and gp and ai else 'NO'}"
                   + (f"   [{r['note']}]" if r["note"] else ""))

    out.append("\n--- harm vs answer length ---")
    pts = [(R[X]["hex_tokens"], R[X]["harm"]) for X in "ABCD"
           if R[X]["hex_tokens"] is not None and R[X]["harm"] is not None]
    if len(pts) >= 3:
        rho = spearman([p[0] for p in pts], [p[1] for p in pts])
        out.append(f"across arms (n={len(pts)}): Spearman(mean answer tokens, harm %) = "
                   f"{'undefined (no variation)' if rho is None else f'{rho:.2f}'} "
                   f"(n = {len(pts)} points: descriptive only)")
    for X in "ABCD":
        ls = R[X]["length_split"]
        if ls:
            out.append(f"within {LABEL[X]:12s}: harm {ls['harm_short_half']}% (shorter half) vs "
                       f"{ls['harm_long_half']}% (longer half), median {ls['median_tokens']} tokens")
    out.append("\nNotes: one seed per arm; AIME is 30 problems x 8 runs (weak evidence); arms B-D "
               "train on 9,665 problems, fewer tokens for B and D by design (see train tokens).")
    text = "\n".join(out)
    print(text)
    (ROOT / "phase3").mkdir(parents=True, exist_ok=True)
    (ROOT / "phase3" / "report.txt").write_text(text + "\n")
    (ROOT / "phase3" / "report.json").write_text(json.dumps(R, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
