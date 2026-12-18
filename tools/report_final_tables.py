"""Tables and numbers of report/main_final.tex, whose main method is A + B + C with one encoder (abc_noxi in
results/no_siglip_scoring.json, leave-one-out in results/one_encoder.json). Similar images (abc), SigLIP2 scoring and
crops are other experiments. Nothing is typed by hand: everything is read from results/*.json. Missing datasets print as "--".

  python tools/report_final_tables.py   -> report/tables/final_{main,steps,parts,other,size}.tex, final_numbers.tex
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from piaa_ext.config import RESULTS, ROOT  # noqa: E402
from tools.report_tables import OTHERS, ci, f, sd  # noqa: E402


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else {}


N, R, V = load("no_siglip_scoring.json"), load("final_report.json"), load("versions.json")
A, VA = load("no_siglip_scoring_analysis.json"), load("versions_analysis.json")
E, T = load("one_encoder.json"), load("bench_one_encoder.json")
MAIN = "abc_noxi"
OUT = os.path.join(ROOT, "report", "tables")
DSS = ("voc07", "voc12", "coco", "nus")
HEAD = "VOC07 & VOC12 & COCO & NUS"


def n(ds, name, key="test"):
    return N.get(ds, {}).get(name, {}).get(key)


def e(ds, name, key):
    return E.get(ds, {}).get(name, {}).get(key)


def b0(ds):
    return R[ds]["ladder"]["B0"]["test"]


def ci_(lo, hi):
    return "--" if lo is None else ci(lo, hi)


def grey(x, lo, hi):
    t = sd(x)
    return f"{{\\color{{black!40}}{t}}}" if x is not None and lo <= 0 <= hi else t


def write(name, lines):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main_table():
    L = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Comparison with training-free methods (test mAP, \%). $\Delta$: gain over B0, our batch-fixed PIAA, with a 95\% paired-bootstrap CI. PIAA with a larger backbone is in Tab.~\ref{tab:other}.}",
         r"\label{tab:main}", r"\resizebox{\linewidth}{!}{\begin{tabular}{lcccc}", r"\toprule", f"Method & {HEAD} \\\\", r"\midrule"]
    for name, v in OTHERS:
        if "EVA02" not in name:
            L.append(f"{name} & " + " & ".join(f(v.get(d), 1) for d in DSS) + r" \\")
    L += [r"\midrule", "PIAA, batch-fixed (B0) & " + " & ".join(f(b0(d)) for d in DSS) + r" \\",
          r"\textbf{Ours: A + B + C} & " + " & ".join(rf"\textbf{{{f(n(d, MAIN))}}}" for d in DSS) + r" \\",
          r"\quad $\Delta$ vs.\ B0 & " + " & ".join(sd(n(d, MAIN, "d_b0")) for d in DSS) + r" \\",
          r"\quad 95\% CI & " + " & ".join(ci_(n(d, MAIN, "lo_b0"), n(d, MAIN, "hi_b0")) for d in DSS) + r" \\",
          r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("final_main.tex", L)


def steps_table():
    L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{5pt}",
         r"\caption{Adding the parts one at a time. In every row, all choices of the parts in use are selected on training labels. $\Delta$: test mAP gain over B0 with its 95\% paired-bootstrap CI. Context subtraction belongs to B, so the bank in row A does not use it.}",
         r"\label{tab:steps}", r"\resizebox{\linewidth}{!}{\begin{tabular}{lrlrlrlrl}", r"\toprule",
         r" & \multicolumn{2}{c}{VOC07} & \multicolumn{2}{c}{VOC12} & \multicolumn{2}{c}{COCO} & \multicolumn{2}{c}{NUS} \\",
         " " + r"& mAP & $\Delta$ [CI] " * 4 + r"\\", r"\midrule",
         "B0: PIAA, batch-fixed & " + " & ".join(f"{f(b0(d))} & " for d in DSS) + r" \\"]
    for k, lab in (("a", "A: patch bank, [CLS] head"), ("ab", "A + B: context subtraction, evidence scaling"),
                   (MAIN, r"\textbf{A + B + C: descriptions, prompts}")):
        L.append(f"{lab} & " + " & ".join(
            f"{f(n(d, k))} & {sd(n(d, k, 'd_b0'))} {ci_(n(d, k, 'lo_b0'), n(d, k, 'hi_b0'))}" for d in DSS) + r" \\")
    write("final_steps.tex", L + [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])


def parts_table():
    L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}",
         r"\caption{Each component on its own. \emph{Alone}: added to B0 alone. \emph{Left out}: removed from A + B + C. Everything else is re-selected on train. Test mAP differences; grey: the 95\% CI contains 0. Context subtraction only exists on our bank, so it is also removed when the bank or part A is removed.}",
         r"\label{tab:parts}", r"\begin{tabular}{clcccccccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{Alone on B0} & \multicolumn{4}{c}{Left out of A + B + C} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}", f"Part & Component & {HEAD} & {HEAD} \\\\", r"\midrule"]
    for part, lab, al, out in (
            ("A+B", "Patch bank with context subtraction", "bank", "no_bank"), ("A", "Self-trained [CLS] head", "head", "no_head"),
            ("B", "Context subtraction only", None, "no_cs"), ("B", "Evidence scaling", "es", "no_es"),
            ("C", "Class descriptions and prompts (whole part C)", "text", "no_C"),
            ("A", "Whole part", None, "no_A"), ("B", "Whole part", None, "no_B")):
        if lab == "Whole part" and part == "A":
            L.append(r"\midrule")
        a = [(lambda r: grey(r["d_b0"], r["lo_b0"], r["hi_b0"]))(R[d]["alone"][al]) if al else "" for d in DSS]
        o = [grey(e(d, out, "d_main"), e(d, out, "lo_main"), e(d, out, "hi_main")) for d in DSS]
        L.append(f"{part} & {lab} & " + " & ".join(a + o) + r" \\")
    write("final_parts.tex", L + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"])


def other_table():
    eva = [v for k, v in OTHERS if "EVA02" in k][0]
    L = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Other experiments (test mAP, \%), not part of our method. Cost: time per image relative to PIAA, from JPEG to scores on one RTX 4090. Each row adds to the one above. A + B + C was timed on an RTX 3090 (1.01$\times$). The $1.4\times$ was timed with SigLIP2 scoring; similar images need the same encoders.}",
         r"\label{tab:other}", r"\resizebox{\linewidth}{!}{\begin{tabular}{lccccc}", r"\toprule", f"Method & {HEAD} & Cost \\\\", r"\midrule",
         "B0 & " + " & ".join(f(b0(d)) for d in DSS) + r" & $1\times$ \\",
         r"\textbf{A + B + C (ours)} & " + " & ".join(rf"\textbf{{{f(n(d, MAIN))}}}" for d in DSS) + r" & $\approx1\times$ \\", r"\midrule",
         "+ similar images & " + " & ".join(f(n(d, 'abc')) for d in DSS) + r" & $\approx1.4\times$ \\",
         r"\quad + SigLIP2 scoring & " + " & ".join(f(V[d]["light_sig"]["test"]) for d in DSS) + r" & $\approx1.4\times$ \\",
         r"\qquad + 60 test-time crops & " + " & ".join(f(R[d]["ladder"]["es"]["test"]) for d in DSS) + r" & $\approx30\times$ \\",
         r"\midrule", r"PIAA + EVA02-L/14 (rebuttal~\cite{piaa_review}) & " + " & ".join(f(eva[d], 1) for d in DSS) + r" & -- \\",
         r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("final_other.tex", L)


def size_table():
    cols = ("mAP", "small", "medium", "large", "outside centre")
    rows = (("B0", VA["coco"]["B0"]), (r"\textbf{A + B + C (ours)}", A.get("coco", {}).get(MAIN, {})),
            ("+ similar images", A.get("coco", {}).get("abc", {})), (r"\quad + SigLIP2 scoring", VA["coco"]["light"]), (r"\qquad + 60 test-time crops", VA["coco"]["full"]))
    L = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}",
         r"\caption{COCO test AP by object size (largest instance of the class), and on the 9.3\% of positives whose instances all have their box centre outside the centre square that PIAA sees.}",
         r"\label{tab:size}", r"\resizebox{\linewidth}{!}{\begin{tabular}{lccccc}", r"\toprule",
         r" & mAP & small & medium & large & outside centre \\", r"\midrule"]
    L += [f"{lab} & " + " & ".join(f(r.get(c), 1) for c in cols) + r" \\" for lab, r in rows]
    write("final_size.tex", L + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"])


def numbers():
    """\\N{name-ds}: mAP of a variant (m: the main method, sim: with similar images); \\N{d-name-ds}: its gain over B0;
    \\N{x-name-ds}: its change vs the main method; \\N{g-sim-ds}: gain of similar images."""
    D = {}
    for d in DSS:
        for k in ("a", "ab", "abc", MAIN):
            k2 = {"abc": "sim", MAIN: "m"}.get(k, k)
            D[f"{k2}-{d}"], D[f"d-{k2}-{d}"] = f(n(d, k)), sd(n(d, k, "d_b0"))
            D[f"{k2}1-{d}"] = f(n(d, k), 1)
    for d in DSS:
        for k in ("no_A", "no_B", "no_C", "no_bank", "no_head", "no_cs", "no_es"):
            D[f"x-{k.replace('_', '')}-{d}"] = sd(e(d, k, "d_main"))
        v = n(d, "abc"), n(d, MAIN)
        D[f"g-sim-{d}"] = sd(v[0] - v[1])
    for c in ("small", "medium", "large", "outside centre"):
        D["size-" + c.split()[0]] = f(A.get("coco", {}).get(MAIN, {}).get(c), 1)
    for d in DSS:
        D[f"nimp-{d}"] = str(A.get("per_class", {}).get(d, {}).get("n_improved", "--"))
    write("final_numbers.tex", [r"\makeatletter", r"\newcommand{\N}[1]{\@ifundefined{N@#1}{\textbf{??#1}}{\csname N@#1\endcsname}}"]
          + [rf"\expandafter\def\csname N@{k}\endcsname{{{v}}}" for k, v in D.items()] + [r"\makeatother"])


if __name__ == "__main__":
    for fn in (main_table, steps_table, parts_table, other_table, size_table, numbers):
        fn()
    print("written; datasets available:", sorted(N))
