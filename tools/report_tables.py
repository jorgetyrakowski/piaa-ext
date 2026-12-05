"""Write the LaTeX tables of the report from results/*.json (numbers are never typed by hand).

  python tools/report_tables.py            -> report/tables/{main,ladder,components,size}.tex
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from piaa_ext.config import RESULTS, ROOT  # noqa: E402

R = json.load(open(os.path.join(RESULTS, "final_report.json")))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "report", "tables")
DSS = ("voc07", "voc12", "coco", "nus")
DSN = {"voc07": "VOC07", "voc12": "VOC12", "coco": "COCO", "nus": "NUS"}
GROUPS = ["text", "views", "full", "bank", "local", "ens", "head", "xi", "es"]
LABEL = {"text": "Prompt set, LLM descriptions, Stage-II $T$", "views": "Multi-scale grid crops (30 views)",
         "full": "Full-frame crops", "bank": "Diverse patch bank (FMB) + context subtraction",
         "local": "Local [CLS] over crops", "ens": "{[CLS]} ensemble (L/14, EVA02-L, SigLIP2)",
         "head": "Self-trained [CLS] head", "xi": "Cross-image refinement (k-NN, prototypes)",
         "es": "Evidence scaling"}
SHORT = {"text": "+ text", "views": "+ multi-scale crops", "full": "+ full-frame crops", "bank": "+ diverse bank + CS",
         "local": "+ local [CLS]", "ens": "+ [CLS] ensemble", "head": "+ [CLS] head", "xi": "+ cross-image",
         "es": "+ evidence scaling"}
PAPER = {"voc07": 92.5, "voc12": 92.2, "coco": 73.2, "nus": 50.6}
OTHERS = [  # training-free, published numbers (mAP)
    ("TagCLIP~\\cite{lin2024tagclip} (448\\,px, from~\\cite{loco})", {"voc07": 92.5, "coco": 72.3, "nus": 41.7}),
    ("LoCo~\\cite{loco}", {"voc07": 93.0, "coco": 76.6, "nus": 45.3}),
    ("PIAA~\\cite{piaa}", PAPER),
    ("PIAA + EVA02-L/14 (rebuttal)", {"voc07": 93.6, "voc12": 93.7, "coco": 80.1, "nus": 49.8}),
]


def f(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def sd(x):
    if x is None:
        return "--"
    return f"{'+' if x >= 0 else '$-$'}{abs(x):.2f}"


def ci(lo, hi):
    return f"{{\\scriptsize[{sd(lo)}, {sd(hi)}]}}"


def get(ds, tab, g, key):
    try:
        return R[ds][tab][g][key]
    except KeyError:
        return None


def main_table():
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3.5pt}",
         "\\caption{Comparison with training-free multi-label recognition methods (mAP, \\%). Ours: every choice is made on train labels; $\\Delta$ is against our batch-fixed PIAA baseline (B0) with a 95\\% paired-bootstrap CI.}",
         "\\label{tab:main}", "\\begin{tabular}{lcccc}", "\\toprule", "Method & VOC07 & VOC12 & COCO & NUS \\\\", "\\midrule"]
    for name, v in OTHERS:
        L.append(name + " & " + " & ".join(f(v.get(d), 1) for d in DSS) + " \\\\")
    L.append("\\midrule")
    L.append("PIAA, batch-fixed (B0) & " + " & ".join(f(get(d, "ladder", "B0", "test")) for d in DSS) + " \\\\")
    L.append("\\textbf{Ours} & " + " & ".join(f"\\textbf{{{f(get(d, 'ladder', 'es', 'test'))}}}" for d in DSS) + " \\\\")
    L.append("\\quad $\\Delta$ vs.\\ B0 & " + " & ".join(
        f"{sd(get(d, 'ladder', 'es', 'd_b0'))}" for d in DSS) + " \\\\")
    L.append("\\quad 95\\% CI & " + " & ".join(ci(get(d, 'ladder', 'es', 'lo_b0'), get(d, 'ladder', 'es', 'hi_b0')) for d in DSS) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def ladder_table():
    L = ["\\begin{table*}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}",
         "\\caption{From the baseline to the final pipeline. Each row unlocks one more group of choices; all groups unlocked so far are re-selected on train labels together with the fusion temperatures. $\\Delta$: test mAP gain over the previous row with its 95\\% paired-bootstrap CI. The order follows Sec.~\\ref{sec:method}; Tab.~\\ref{tab:components} gives order-free views.}",
         "\\label{tab:ladder}", "\\begin{tabular}{l" + "rl" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in DSS) + " \\\\",
         " & " + " & ".join("mAP & $\\Delta$ [CI]" for _ in DSS) + " \\\\", "\\midrule",
         "PIAA (paper) & " + " & ".join(f"{f(PAPER[d], 1)} &" for d in DSS) + " \\\\",
         "B0: PIAA, batch-fixed, temperatures on train & " + " & ".join(f"{f(get(d, 'ladder', 'B0', 'test'))} &" for d in DSS) + " \\\\"]
    for g in GROUPS:
        cells = []
        for d in DSS:
            cells.append(f"{f(get(d, 'ladder', g, 'test'))} & {sd(get(d, 'ladder', g, 'd_prev'))} {ci(get(d, 'ladder', g, 'lo_prev'), get(d, 'ladder', g, 'hi_prev'))}")
        name = SHORT[g] if g != "es" else "\\textbf{" + SHORT[g] + " = Ours}"
        L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def components_table():
    L = ["\\begin{table*}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}",
         "\\caption{Each component in isolation. \\emph{Alone}: added to B0 alone (its choices and the temperatures re-selected on train). \\emph{Leave-one-out}: removed from the final pipeline, everything else re-selected on train. Test mAP differences; grey: 95\\% CI contains 0.}",
         "\\label{tab:components}", "\\begin{tabular}{l" + "c" * 8 + "}", "\\toprule",
         " & \\multicolumn{4}{c}{Alone on B0} & \\multicolumn{4}{c}{Leave-one-out from Ours} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Component & " + " & ".join(DSN[d] for d in DSS) + " & " + " & ".join(DSN[d] for d in DSS) + " \\\\", "\\midrule"]

    def cell(d, tab, g, ref):
        x, lo, hi = get(d, tab, g, f"d_{ref}"), get(d, tab, g, f"lo_{ref}"), get(d, tab, g, f"hi_{ref}")
        if x is None:
            return "--"
        s = sd(x)
        return f"{{\\color{{black!40}}{s}}}" if lo is not None and lo <= 0 <= hi else s
    for g in GROUPS:
        L.append(LABEL[g] + " & " + " & ".join(cell(d, "alone", g, "b0") for d in DSS) + " & "
                 + " & ".join(cell(d, "loo", g, "prev") for d in DSS) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def analysis_table():
    A = json.load(open(os.path.join(RESULTS, "final_analysis.json")))["coco"]
    rows = ["B0", "+ crops", "+ full frame", "Final", "Final w/o full frame"]
    L = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3.5pt}",
         "\\caption{COCO test AP by object size (largest instance of the class) and on the %.1f\\%% of positives for which every instance has its box centre outside the centre square that centre crops are cut from. Rows follow the ladder of Tab.~\\ref{tab:ladder}.}" % (100 * A["_outside_fraction"]),
         "\\label{tab:size}", "\\begin{tabular}{lccccc}", "\\toprule",
         " & mAP & small & medium & large & outside centre \\\\", "\\midrule"]
    for r in rows:
        v = A[r]
        name = {"Final": "\\textbf{Ours}", "Final w/o full frame": "Ours w/o full-frame crops", "+ crops": "+ multi-scale crops",
                "+ full frame": "+ full-frame crops"}.get(r, r)
        L.append(name + " & " + " & ".join(f(v[k], 1) for k in ("mAP", "small", "medium", "large", "outside centre")) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def fit(tex):
    """Scale the tabular to the float width (columnwidth for table, textwidth for table*)."""
    w = "\\textwidth" if "table*" in tex else "\\linewidth"
    tex = re.sub(r"(\\begin\{tabular\})", lambda m: "\\resizebox{%s}{!}{%s" % (w, m.group(1)), tex, count=1)
    return tex.replace("\\end{tabular}", "\\end{tabular}}", 1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("main", main_table), ("ladder", ladder_table), ("components", components_table), ("size", analysis_table)):
        open(os.path.join(OUT, f"{name}.tex"), "w").write((fn() if name == "components" else fit(fn())) + "\n")
    print("wrote", OUT, "datasets:", [d for d in DSS if d in R])
