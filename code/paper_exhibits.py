"""Every number, table and figure in the paper, built from saved outputs (plus two light regressions).

Inputs: output/did.csv, did_workforce.csv, event_*.csv, beta_checks.csv, numbers.json (analysis.py, pilot_workforce.py,
pilot_beta.py); output/talk_v2.log (pilot_talk.py); output/lazy_prices_portfolios.csv and similarity.csv
(lazy_prices.py both sim_tf); output/obfuscation.csv (obfuscation.py).
Writes paper/numbers.tex, paper/tables/*.tex, paper/figures/*.pdf.
Run: python3 code/paper_exhibits.py
"""
import json, pathlib, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import analysis as A
import pilot_workforce as W
from lazy_prices import hac
A.SAMPLE_V = "_v2"  # importing lazy_prices pins the original sample; the main analysis uses the repaired one

ROOT = A.ROOT
OUT = ROOT / "output"
PAP = ROOT / "paper"
TAB = PAP / "tables"; TAB.mkdir(exist_ok=True)
FIG = PAP / "figures"; FIG.mkdir(exist_ok=True)
N = {}


def mac(k, v, fmt="{:.1f}"):
    v = v if isinstance(v, str) else fmt.format(v)
    v = v[1:] if re.fullmatch(r"-0\.0+", v) else v
    N[re.sub(r"[^A-Za-z]", "", k)] = ("$-$" + v[1:]) if v.startswith("-") else v


def pct(b):  # log points -> percent, 1 decimal
    return 100 * b


TESTS = []  # every (label, b, se) printed in a table, for the Benjamini-Hochberg count


def star(b, se, lab=None):
    TESTS.append((lab or f"t{len(TESTS)}", b, se))
    t = abs(b / se) if se else 0
    return "^{***}" if t > 2.576 else "^{**}" if t > 1.96 else "^{*}" if t > 1.645 else ""


def cell(b, se, scale=1.0, d=2):
    v = f"{b * scale:.{d}f}"
    v = v[1:] if re.fullmatch(r"-0\.0+", v) else v
    return f"${v}{star(b, se)}$", f"$({se * scale:.{d}f})$"


def samples():
    f = A.firms()
    w = W.workforce(f)
    g = f.join(w[["firmgenaiexp_estz_total"]], how="inner")
    g["wexp"] = (g.firmgenaiexp_estz_total - g.firmgenaiexp_estz_total.mean()) / g.firmgenaiexp_estz_total.std()
    M = pd.read_csv(ROOT / "data/monthly_vol.csv")
    M = M[M.ticker.isin(f.index)].copy()
    M = M.join(f[["exp", "sic2", "sizeq", "tech"]], on="ticker").join(g[["wexp"]], on="ticker")
    for c in ["rv", "ivol", "svol"]:
        M["l" + c] = np.log(M[c].clip(lower=1e-4))
    M["sic2m"] = M.sic2 + "_" + M.month
    M["sizem"] = M.sizeq.astype(str) + "_" + M.month
    return f, g, M


def table_sample(f, g, M):
    rows = [("Firms", f"{len(f):,}", f"{len(g):,}"),
            ("Firm-months, Jan 2019--Nov 2026", f"{len(M):,}", f"{M.wexp.notna().sum():,}"),
            ("Industries (two-digit SIC)", f"{f.sic2.nunique()}", f"{g.sic2.nunique()}"),
            ("Median market value, Nov 2022 (\\$bn)", f"{f.mcap_2022_11.median() / 1e9:.1f}", f"{g.mcap_2022_11.median() / 1e9:.1f}"),
            ("Share in SIC 35, 36, 73 (tech)", f"{f.tech.mean():.2f}", f"{g.tech.mean():.2f}"),
            ("Share of 10-Ks with any AI phrase", f"{f['any'].mean():.2f}", f"{g['any'].mean():.2f}"),
            ("AI phrases per 10,000 words: mean", f"{f.aiint.mean():.2f}", f"{g.aiint.mean():.2f}"),
            ("AI phrases per 10,000 words: 90th pct.", f"{f.aiint.quantile(.9):.2f}", f"{g.aiint.quantile(.9):.2f}")]
    within = g.wexp - g.wexp.groupby(g.sic2).transform("mean")
    within10 = f.exp - f.exp.groupby(f.sic2).transform("mean")
    rows.append(("Share of exposure variance within industry", f"{within10.var() / f.exp.var():.2f}", f"{within.var() / g.wexp.var():.2f}"))
    mac("nfirms", f"{len(f):,}", None); mac("nfirmsw", f"{len(g):,}", None)
    mac("nfm", f"{len(M):,}", None); mac("nind", f"{f.sic2.nunique()}", None)
    mac("shareany", 100 * f["any"].mean(), "{:.0f}")
    mac("correxp", g.wexp.corr(g.exp), "{:.2f}")
    mac("withinten", 100 * within10.var() / f.exp.var(), "{:.0f}")
    mac("withinw", 100 * within.var() / g.wexp.var(), "{:.0f}")
    pre = M[(M.month >= "2020-12") & (M.month <= "2022-11")].groupby("ticker").rv.mean()
    mac("rvmatched", pre[pre.index.isin(g.index)].mean(), "{:.2f}"); mac("rvunmatched", pre[~pre.index.isin(g.index)].mean(), "{:.2f}")
    body = "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in rows)
    (TAB / "sample.tex").write_text(
        "\\begin{tabular}{lcc}\n\\toprule\n & 10-K sample & Workforce sample \\\\\n\\midrule\n" + body +
        "\n\\bottomrule\n\\end{tabular}\n")


def table_main(M):
    d10 = pd.read_csv(OUT / "did.csv"); dw = pd.read_csv(OUT / "did_workforce.csv")
    # 10-K exposure without industry effects (same spec as the workforce 'no industry FE' row)
    extra = []
    for y in ["lrv", "livol", "lsvol", "beta"]:
        b, se, n, G = A.did(M, y, expvar="exp", fes=("ticker", "month", "sizem"))
        extra.append((y, "no industry FE", b, se, n, G))
    d10 = pd.concat([d10, pd.DataFrame(extra, columns=["y", "spec", "b", "se", "n", "clusters"])])
    get10 = lambda y, s: d10[(d10.y == y) & (d10.spec == s)].iloc[0]
    getw = lambda y, s: dw[(dw.y == y) & (dw.spec == s)].iloc[0]
    ys = [("lrv", "Total volatility (log)"), ("livol", "Idiosyncratic volatility (log)"),
          ("lsvol", "Systematic volatility (log)"), ("beta", "Market beta")]
    lines = []
    for y, lab in ys:
        sc = 100 if y != "beta" else 1
        dd = 1 if y != "beta" else 3
        cells = [cell(*get10(y, "no industry FE")[["b", "se"]], sc, dd), cell(*get10(y, "Main")[["b", "se"]], sc, dd),
                 cell(*getw(y, "no industry FE")[["b", "se"]], sc, dd), cell(*getw(y, "within SIC2")[["b", "se"]], sc, dd)]
        lines.append(lab + " & " + " & ".join(c[0] for c in cells) + " \\\\")
        lines.append(" & " + " & ".join(c[1] for c in cells) + " \\\\[2pt]")
    n10 = int(get10("lrv", "Main").n); nw_ = int(getw("lrv", "within SIC2").n)
    (TAB / "main.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{10-K AI mentions} & \\multicolumn{2}{c}{Workforce exposure} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & (1) & (2) & (3) & (4) \\\\\n\\midrule\n" + "\n".join(lines) +
        "\n\\midrule\nFirm effects & Yes & Yes & Yes & Yes \\\\\nSize $\\times$ month effects & Yes & Yes & Yes & Yes \\\\\n"
        "Industry $\\times$ month effects & No & Yes & No & Yes \\\\\n"
        f"Firm-months & {n10:,} & {n10:,} & {nw_:,} & {nw_:,} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
    for y in ["lrv", "livol", "lsvol"]:
        r = get10(y, "Main"); mac(f"ten{y}", pct(r.b)); mac(f"ten{y}se", pct(r.se))
        r = getw(y, "within SIC2"); mac(f"w{y}", pct(r.b)); mac(f"w{y}se", pct(r.se))
        r = get10(y, "no industry FE"); mac(f"tenraw{y}", pct(r.b)); mac(f"tenraw{y}se", pct(r.se))
        r = getw(y, "no industry FE"); mac(f"wraw{y}", pct(r.b)); mac(f"wraw{y}se", pct(r.se))
    for nm, r in [("tenbeta", get10("beta", "Main")), ("wbeta", getw("beta", "within SIC2")),
                  ("tenbetaplac", get10("beta", "Placebo date Dec 2020")), ("wbetaplac", getw("beta", "placebo Dec 2020")),
                  ("tenbetaext", get10("beta", "Extended to Nov 2026")), ("wbetaext", getw("beta", "extended to Nov 2026"))]:
        mac(nm, r.b, "{:.3f}"); mac(nm + "se", r.se, "{:.3f}")
    # largest effect ruled out (upper end of 95% CI, total vol, within industry)
    mac("tenhi", pct(get10("lrv", "Main").b + 1.96 * get10("lrv", "Main").se))
    mac("tenlo", pct(get10("lrv", "Main").b - 1.96 * get10("lrv", "Main").se))
    mac("whi", pct(getw("lrv", "within SIC2").b + 1.96 * getw("lrv", "within SIC2").se))
    mac("wlo", pct(getw("lrv", "within SIC2").b - 1.96 * getw("lrv", "within SIC2").se))
    # robustness table: total and idiosyncratic volatility, both exposures (rows from the revision marked in the note)
    RC = pd.read_csv(OUT / "robustness_checks.csv")
    getr = lambda blk, ex, y, sp: RC[(RC.block == blk) & (RC.exposure == ex) & (RC.y == y) & (RC.spec == sp)].iloc[0]
    specs = [("Baseline", ("did", "Main"), ("did", "within SIC2")),
             ("SE clustered by firm and month", ("rc", "cluster", "main firm+month"), ("rc", "cluster", "main firm+month")),
             ("SE clustered by industry", ("rc", "cluster", "main SIC2"), ("rc", "cluster", "main SIC2")),
             ("Window extended to Nov 2026", ("did", "Extended to Nov 2026"), ("did", "extended to Nov 2026")),
             ("No industry effects", ("rc", "grain", "none"), ("rc", "grain", "none")),
             ("One-digit SIC $\\times$ month", ("rc", "grain", "SIC1"), ("rc", "grain", "SIC1")),
             ("Three-digit SIC $\\times$ month", ("rc", "grain", "SIC3"), ("rc", "grain", "SIC3")),
             ("+ exposure $\\times$ linear trend", ("rc", "trend", "exposure x linear trend"), ("rc", "trend", "exposure x linear trend")),
             ("Post from March 2023", ("rc", "date", "Post from 2023-03"), ("rc", "date", "Post from 2023-03")),
             ("Post from June 2023", ("rc", "date", "Post from 2023-06"), ("rc", "date", "Post from 2023-06")),
             ("Weighted by $\\sqrt{\\text{market value}}$", ("rc", "weighted", "main w_sqrt"), ("rc", "weighted", "main w_sqrt")),
             ("Weighted by market value", ("rc", "weighted", "main w_cap"), ("rc", "weighted", "main w_cap")),
             ("Weighted by market value, without the 20 largest firms", ("rc", "size", "main w_cap no top20"), ("rc", "size", "main w_cap no top20")),
             ("Firms worth \\$10bn or more", ("rc", "size", "main ge10bn"), ("rc", "size", "main ge10bn")),
             ("Firms worth less than \\$10bn", ("rc", "size", "main lt10bn"), ("rc", "size", "main lt10bn")),
             ("+ pre-period volatility quintile $\\times$ month", ("did", "+ pre-vol quintile x month"), ("rc", "prevol", "main")),
             ("Top-quintile exposure (0/1)", ("did", "Top-quintile exposure"), ("did", "top quintile")),
             ("Drop tech (SIC 35, 36, 73)", ("did", "Drop tech (SIC 35,36,73)"), ("did", "drop tech")),
             ("Drop financials", ("did", "Drop financials"), None),
             ("Placebo: release dated Dec 2020", ("did", "Placebo date Dec 2020"), ("did", "placebo Dec 2020")),
             ("Core-task workforce exposure", None, ("did", "core tasks"))]
    lines = []
    for lab, s10, sw in specs:
        cs = []
        for ex, spec, getd in [("10k", s10, get10), ("wf", sw, getw)]:
            for y in ["lrv", "livol"]:
                if spec is None:
                    cs.append(("", "")); continue
                if spec[0] == "rc" and RC[(RC.block == spec[1]) & (RC.exposure == ex) & (RC.y == y) & (RC.spec == spec[2])].empty:
                    cs.append(("", "")); continue
                r = getd(y, spec[1]) if spec[0] == "did" else getr(spec[1], ex, y, spec[2])
                cs.append(cell(r.b, r.se, 100, 1))
        lines.append(lab + " & " + " & ".join(f"{a} {b}" if a else "" for a, b in cs) + " \\\\")
    (TAB / "robust.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{10-K AI mentions} & \\multicolumn{2}{c}{Workforce exposure} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & Total & Idiosyncratic & Total & Idiosyncratic \\\\\n\\midrule\n" +
        "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    for ex, nm in [("10k", "ten"), ("wf", "w")]:
        for sp, k in [("main firm+month", "tw"), ("ext firm", "ext")]:
            r = getr("cluster", ex, "lrv", sp); mac(f"{nm}{k}lrv", pct(r.b)); mac(f"{nm}{k}lrvse", pct(r.se))
            mac(f"{nm}{k}hi", pct(r.b + 1.96 * r.se)); mac(f"{nm}{k}lo", pct(r.b - 1.96 * r.se))
        r = getr("cluster", ex, "lrv", "main firm"); mac(f"{nm}mde", 2.8 * pct(r.se))
        r = getr("cluster", ex, "beta", "main firm+month"); mac(f"{nm}betatwse", r.se, "{:.3f}")
        r = getr("trend", ex, "lrv", "exposure x linear trend"); mac(f"{nm}trend", pct(r.b)); mac(f"{nm}trendse", pct(r.se))
        mac(f"{nm}trendhi", pct(r.b + 1.96 * r.se)); mac(f"{nm}trendlo", pct(r.b - 1.96 * r.se))
        r = getr("trend", ex, "beta", "exposure x linear trend"); mac(f"{nm}betatrend", r.b, "{:.3f}"); mac(f"{nm}betatrendse", r.se, "{:.3f}")
        for g, gl in [("none", "none"), ("SIC1", "one"), ("SIC3", "three")]:
            r = getr("grain", ex, "lrv", g); mac(f"{nm}grain{gl}", pct(r.b)); mac(f"{nm}grain{gl}se", pct(r.se))
    for ex, nm in [("10k", "ten"), ("wf", "w")]:
        r = getr("cluster", ex, "lsvol", "ext firm"); r2 = getr("cluster", ex, "lsvol", "ext firm+month")
        mac(f"{nm}extlsvol", pct(r.b)); mac(f"{nm}extlsvolse", pct(r.se)); mac(f"{nm}extlsvoltw", pct(r2.se))
    for ex, nm in [("10k", "ten"), ("wf", "w")]:
        for wn, wl in [("w_cap", "cap"), ("w_sqrt", "sqrt")]:
            for win, wl2 in [("main", ""), ("ext", "ext")]:
                r = getr("weighted", ex, "lrv", f"{win} {wn}"); k = f"{nm}{wl}{wl2}"
                mac(k, pct(r.b)); mac(k + "se", pct(r.se)); mac(k + "hi", pct(r.b + 1.96 * r.se))
    r = getr("prevol", "wf", "lrv", "main"); mac("wprevol", pct(r.b)); mac("wprevolse", pct(r.se))
    for ex, nm in [("10k", "ten"), ("wf", "w")]:
        for win, wl in [("main", ""), ("ext", "ext")]:
            for sp, k in [("ge10bn", "big"), ("lt10bn", "small"), ("w_cap no top10", "capxten"), ("w_cap no top20", "capxtw")]:
                r = getr("size", ex, "lrv", f"{win} {sp}"); kk = f"{nm}{k}{wl}"
                mac(kk, pct(r.b)); mac(kk + "se", pct(r.se)); mac(kk + "hi", pct(r.b + 1.96 * r.se)); mac(kk + "lo", pct(r.b - 1.96 * r.se))
    rj = json.loads((OUT / "robustness_numbers.json").read_text())
    for ex in ["10k", "wf"]:
        for nm in ["pre", "post"]:
            for cn, cs in [("", ""), ("_tw", "tw")]:
                if f"evjoint_{ex}_{nm}{cn}" not in rj:
                    continue
                pv = rj[f"evjoint_{ex}_{nm}{cn}"][2]
                mac(f"evjoint{ex.replace('10k', 'ten')}{nm}{cs}", f"={pv:.2f}" if pv >= 0.001 else "<0.001", None)
    for ex, nm in [("10k", "ten"), ("wf", "w")]:
        for c, k in [("syn_diff", "syndiff"), ("syn_spy", "synspy"), ("own_bS", "ownbs")]:
            for per, pk in [("2023-24", "early"), ("2025-26", "")]:
                r = getr("fixedload", ex, c, per); mac(f"{nm}{k}{pk}", r.b, "{:.3f}"); mac(f"{nm}{k}{pk}se", r.se, "{:.3f}")
                mac(f"{nm}{k}{pk}lo", r.b - 1.96 * r.se, "{:.2f}"); mac(f"{nm}{k}{pk}hi", r.b + 1.96 * r.se, "{:.2f}")
        mac(f"{nm}corrpres", rj[f"corr_exp_preS_{ex}"], "{:.2f}")
    r = get10("lrv", "+ pre-vol quintile x month"); mac("tenprevol", pct(r.b)); mac("tenprevolse", pct(r.se))
    mac("tenprevolhi", pct(r.b + 1.96 * r.se))
    r = get10("lrv", "Placebo date Dec 2020"); mac("tenplac", pct(r.b)); mac("tenplacse", pct(r.se))
    r = getw("lrv", "top quintile"); mac("wtop", pct(r.b)); mac("wtopse", pct(r.se))
    r = get10("lrv", "Drop tech (SIC 35,36,73)"); mac("tennotech", pct(r.b)); mac("tennotechse", pct(r.se))


def fig_events():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for a, (fn, title) in zip(ax, [("event_lrv.csv", "10-K AI mentions"), ("event_workforce_lrv.csv", "Workforce exposure")]):
        e = pd.read_csv(OUT / fn).sort_values("order")
        x = np.arange(len(e))
        a.axhline(0, color="0.6", lw=0.8)
        a.errorbar(x, 100 * e.b, yerr=196 * e.se, fmt="o", color="#1f4e79", ms=3.5, capsize=2, lw=1)
        k = list(e.lab).index("Dec2022")
        a.axvline(k - 0.5, color="#c0392b", ls="--", lw=1)
        a.set_xticks(x[::2]); a.set_xticklabels([l[:3] + " " + l[3:] for l in e.lab[::2]], rotation=60, fontsize=7)
        a.set_title(title, fontsize=9)
    ax[0].set_ylabel("Total volatility, % per s.d. of exposure", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "event_vol.pdf")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for fn, lab, c, off in [("event_beta_spy.csv", "Beta on S\\&P 500 (cap-weighted)".replace("\\", ""), "#1f4e79", -0.12),
                            ("event_beta_rsp.csv", "Beta on equal-weight S&P 500", "#c0392b", 0.12)]:
        e = pd.read_csv(OUT / fn).sort_values("order"); x = np.arange(len(e))
        ax.errorbar(x + off, e.b, yerr=1.96 * e.se, fmt="o", color=c, ms=3.5, capsize=2, lw=1, label=lab)
    ax.axhline(0, color="0.6", lw=0.8); ax.axvline(list(e.lab).index("Dec2022") - 0.5, color="#c0392b", ls="--", lw=1)
    ax.set_xticks(x[::2]); ax.set_xticklabels([l[:3] + " " + l[3:] for l in e.lab[::2]], rotation=60, fontsize=7)
    ax.set_ylabel("Beta per s.d. of workforce exposure", fontsize=8); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "event_beta.pdf")


def table_beta():
    """Betas on four market proxies and their differences (robustness_checks.py), both exposures, two post periods."""
    RC = pd.read_csv(OUT / "robustness_checks.csv")
    g = lambda ex, y, sp: RC[(RC.block == "beta") & (RC.exposure == ex) & (RC.y == y) & (RC.spec == sp)].iloc[0]
    labs = [("spy", "S\\&P 500, cap-weighted (SPY)"), ("ff", "US market, value-weighted (Fama--French)"),
            ("rsp", "S\\&P 500, equal-weighted (RSP)"), ("ew", "Sample firms, equal-weighted"),
            ("spy_rsp", "Difference: SPY $-$ RSP"), ("ff_rsp", "Difference: Fama--French $-$ RSP")]
    lines = []
    for y, lab in labs:
        if y == "spy_rsp":
            lines.append("\\midrule")
        c, t = [], []
        for ex in ["10k", "wf"]:
            for per in ["2023-24", "2025-26"]:
                r = g(ex, y, f"{per} firm"); r2 = g(ex, y, f"{per} firm+month")
                a, b = cell(r.b, r.se, 1, 3); c.append(a); t.append(f"{b} $[{r2.se:.3f}]$")
        lines.append(lab + " & " + " & ".join(c) + " \\\\")
        lines.append(" & " + " & ".join(t) + " \\\\[2pt]")
    lines.append("\\midrule")
    for c, lab in [("syn_diff", "SPY $-$ RSP implied by unchanged loadings"), ("own_bS", "Own loading on SPY $-$ RSP, given RSP")]:
        cc, tt = [], []
        for ex in ["10k", "wf"]:
            for per in ["2023-24", "2025-26"]:
                r = RC[(RC.block == "fixedload") & (RC.exposure == ex) & (RC.y == c) & (RC.spec == per)].iloc[0]
                a, b = cell(r.b, r.se, 1, 3); cc.append(a); tt.append(b)
        lines.append(lab + " & " + " & ".join(cc) + " \\\\")
        lines.append(" & " + " & ".join(tt) + " \\\\[2pt]")
    (TAB / "beta.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{10-K AI mentions} & \\multicolumn{2}{c}{Workforce exposure} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nMarket measure & 2023--24 & 2025--26 & 2023--24 & 2025--26 \\\\\n\\midrule\n" +
        "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    for ex, nm in [("wf", ""), ("10k", "ten")]:
        for y, k in [("spy", "spy"), ("rsp", "rsp"), ("ff", "ff"), ("ew", "ew"), ("spy_rsp", "diff"), ("ff_rsp", "ffdiff")]:
            r = g(ex, y, "2025-26 firm"); r2 = g(ex, y, "2025-26 firm+month")
            mac(f"{nm}beta{k}", r.b, "{:.3f}"); mac(f"{nm}beta{k}se", r.se, "{:.3f}"); mac(f"{nm}beta{k}tw", r2.se, "{:.3f}")
            mac(f"{nm}beta{k}hi", r.b + 1.96 * r.se, "{:.3f}")
    r = g("wf", "spy_rsp", "2023-24 firm"); mac("betadiffearly", r.b, "{:.3f}"); mac("betadiffearlyse", r.se, "{:.3f}")


def table_quint():
    RC = pd.read_csv(OUT / "robustness_checks.csv"); Q = RC[RC.block == "quintile"]
    js = json.loads((OUT / "robustness_numbers.json").read_text())
    lines = []
    for q in [2, 3, 4, 5]:
        c = []
        for y in ["lrv", "livol", "beta"]:
            r = Q[(Q.y == y) & (Q.spec == f"main q{q} vs q1")].iloc[0]
            sc, d = (100, 1) if y != "beta" else (1, 3)
            a, b = cell(r.b, r.se, sc, d); c.append(f"{a} {b}")
        lines.append(f"Fifth {q} $\\times$ Post & " + " & ".join(c) + " \\\\")
    lines.append("\\midrule")
    for w, lab in [("main", "Joint test, Dec 2020--Nov 2024 ($p$)"), ("ext", "Joint test, to Nov 2026 ($p$)"),
                   ("placebo", "Joint test, placebo Dec 2020 ($p$)")]:
        lines.append(lab + " & " + " & ".join(f"{js[f'qjoint_{y}_{w}']:.2f}" for y in ["lrv", "livol", "beta"]) + " \\\\")
    (TAB / "quint.tex").write_text("\\begin{tabular}{lccc}\n\\toprule\n & Total vol. & Idiosyncratic vol. & Beta \\\\\n\\midrule\n" +
                                   "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    for q in [3, 4, 5]:
        r = Q[(Q.y == "lrv") & (Q.spec == f"main q{q} vs q1")].iloc[0]; mac(f"qlrv{'abcdef'[q]}", pct(r.b)); mac(f"qlrv{'abcdef'[q]}se", pct(r.se))
    mac("qjointmain", js["qjoint_lrv_main"], "{:.2f}"); mac("qjointext", js["qjoint_lrv_ext"], "{:.2f}")
    mac("qjointplac", js["qjoint_lrv_placebo"], "{:.2f}")


def other_tests():
    rows = []
    js = json.loads((OUT / "numbers.json").read_text())
    rj = json.loads((OUT / "robustness_numbers.json").read_text())
    rows.append(("Stress", "Extra move on days with VIX $\\ge$ 30, after vs before (pp)", js["st_int"], js["st_int_se"], "{:.3f}"))
    rows.append(("Stress", "\\quad same, before-period from Dec 2020", *rj["hvint_pre from Dec 2020"][:2], "{:.3f}"))
    rows.append(("Stress", "Extra move per pp of market move, after vs before (pp)", js["spy_int"], js["spy_int_se"], "{:.3f}"))
    rows.append(("Stress", "\\quad same, before-period from Dec 2020", *rj["spyint_pre from Dec 2020"], "{:.3f}"))
    mac("stint", js["st_int"], "{:.3f}"); mac("stintse", js["st_int_se"], "{:.3f}")
    mac("hvpre", js["hv_pre"], "{:.0f}"); mac("hvpost", js["hv_post"], "{:.0f}")
    mac("spyint", js["spy_int"], "{:.3f}"); mac("spyintse", js["spy_int_se"], "{:.3f}")
    mac("spyintnc", rj["spyint_pre from Dec 2020"][0], "{:.3f}"); mac("spyintncse", rj["spyint_pre from Dec 2020"][1], "{:.3f}")
    mac("stintnc", rj["hvint_pre from Dec 2020"][0], "{:.3f}"); mac("stintncse", rj["hvint_pre from Dec 2020"][1], "{:.3f}")
    mac("hvprenc", rj["hvint_pre from Dec 2020"][2], "{:.0f}")
    for k in ["chatgpt", "gpt4", "nvidia", "deepseek"]:
        mac(f"named{k}", rj[f"named_{k}"], "{:.2f}"); mac(f"named{k}z", rj[f"named_{k}_z"], "{:.1f}")
    mac("namednvidiarank", rj["named_nvidia_rank"], "{:.0f}"); mac("ndays", f"{rj['ndays']:,}", None)
    mac("slopemean", rj["slope_mean"], "{:.2f}"); mac("slopesd", rj["slope_sd"], "{:.2f}")
    mac("corrnineteen", rj["corr_spy_rsp_2019"], "{:.2f}"); mac("corrtwentytwo", rj["corr_spy_rsp_2022"], "{:.2f}")
    mac("corrtwentyfour", rj["corr_spy_rsp_2024"], "{:.2f}"); mac("corrtwentyfive", rj["corr_spy_rsp_2025"], "{:.2f}")
    mac("corrtwentysix", rj["corr_spy_rsp_2026"], "{:.2f}")
    mac("yoy", 100 * rj["yoy_abs"], "{:.0f}"); mac("yoynet", 100 * rj["yoy_abs_net"], "{:.0f}")
    mac("sdlrv", rj["sd_lrv_cross"], "{:.2f}")
    t = (OUT / "talk_v2.log").read_text()
    m = re.search(r"aiq b: n=(\d+) firms=(\d+) treated firms=(\d+).*?post \(0\.\.4\) vs -1: ([-\d.]+) \(([\d.]+)\)", t, re.S)
    rows.append(("AI talk", "Loading on AI fund after first mention", float(m.group(4)), float(m.group(5)), "{:.3f}"))
    mac("talktreated", m.group(3), None); mac("talkb", float(m.group(4)), "{:.3f}"); mac("talkse", float(m.group(5)), "{:.3f}")
    m2 = re.search(r"aiq pr2:.*?post \(0\.\.4\) vs -1: ([-\d.]+) \(([\d.]+)\); pre \(-4\.\.-2\) vs -1: ([-\d.]+) \(([\d.]+)\)", t, re.S)
    rows.append(("AI talk", "Share of return variance explained by AI fund (pp)", float(m2.group(1)), float(m2.group(2)), "{:.2f}"))
    rows.append(("AI talk", "\\quad same, quarters $-4$ to $-2$ vs $-1$ (pre-trend)", float(m2.group(3)), float(m2.group(4)), "{:.2f}"))
    mac("talkrtwo", float(m2.group(1)), "{:.2f}"); mac("talkrtwose", float(m2.group(2)), "{:.2f}")
    mac("talkrtwopre", float(m2.group(3)), "{:.2f}"); mac("talkrtwopres", float(m2.group(4)), "{:.2f}")
    mac("talkany", re.search(r"with any genAI mention by Nov 2026: (\d+)", t).group(1), None)
    # lazy prices
    P = pd.read_csv(OUT / "lazy_prices_portfolios.csv", parse_dates=["month"]).dropna(subset=["mktrf"])
    X = P[["mktrf", "smb", "hml"]].values; post = P.post.values
    pre_b, pre_se = hac(P.ls_ew.values[post == 0] * 100, X[post == 0])
    po_b, po_se = hac(P.ls_ew.values[post == 1] * 100, X[post == 1])
    b, se = hac(P.ls_ew.values * 100, np.column_stack([post, X, X * post[:, None]]))
    rows.append(("Filings", "Lazy-prices alpha before release (\\% a month)", pre_b[0], pre_se[0], "{:.2f}"))
    rows.append(("Filings", "Lazy-prices alpha, after minus before", b[1], se[1], "{:.2f}"))
    mac("lazypre", pre_b[0], "{:.2f}"); mac("lazyprese", pre_se[0], "{:.2f}")
    mac("lazypost", po_b[0], "{:.2f}"); mac("lazypostse", po_se[0], "{:.2f}")
    mac("lazydiff", b[1], "{:.2f}"); mac("lazydiffse", se[1], "{:.2f}"); mac("lazymonths", len(P), "{:.0f}")
    O = pd.read_csv(OUT / "obfuscation.csv")
    r = O[(O["sample"] == "all") & (O.y == "lwords") & (O.news == "loss")].iloc[0]
    rows.append(("Filings", "Extra length of loss filings (log points)", r.b_news, r.se_news, "{:.3f}"))
    rows.append(("Filings", "Change in extra length after release", r.b_news_post, r.se_news_post, "{:.3f}"))
    mac("lossb", 100 * r.b_news); mac("lossse", 100 * r.se_news); mac("losspost", 100 * r.b_news_post); mac("losspostse", 100 * r.se_news_post)
    mac("nfilings", f"{int(r.n):,}", None)
    X2 = pd.read_csv(OUT / "obfuscation_extra.csv")
    r2 = X2[(X2.spec == "placebo Dec2020") & (X2.y == "lwords")].iloc[0]
    rows.append(("Filings", "\\quad same, placebo release Dec 2020", r2.b, r2.se, "{:.3f}"))
    mac("lossplac", 100 * r2.b); mac("lossplacse", 100 * r2.se)
    r3 = O[(O["sample"] == "10-K") & (O.y == "dlwords") & (O.news == "decline")].iloc[0]
    rows.append(("Filings", "10-K length response to earnings decline, change after release", r3.b_news_post, r3.se_news_post, "{:.3f}"))
    mac("decpost", 100 * r3.b_news_post); mac("decpostse", 100 * r3.se_news_post)
    # rewrite test, main spec: 1 - tf-idf cosine, workforce exposure, within industry
    f = A.firms(); w = W.workforce(f)
    S = pd.read_csv(OUT / "similarity.csv", parse_dates=["fd"]).join(f[["sic2"]], on="ticker").join(w[["firmgenaiexp_estz_total"]], on="ticker")
    S["wexp"] = (S.firmgenaiexp_estz_total - S.firmgenaiexp_estz_total.mean()) / S.firmgenaiexp_estz_total.std()
    S["chg"] = (1 - S.sim); S["chg"] = S.chg.clip(upper=S.chg.quantile(0.99))
    S["post"] = (S.fd >= "2022-12-01").astype(float); S["x"] = S.wexp * S.post
    S["ff"] = S.ticker + "_" + S.form; S["fqs"] = S.form + "_" + S.fd.dt.to_period("Q").astype(str) + "_" + S.sic2.astype(str)
    d = S.dropna(subset=["chg", "wexp"])
    rr, n, G = A.fe_ols(d, "chg", ["x"], ["ff", "fqs"], "ticker")
    rows.append(("Filings", "Text change vs a year earlier (workforce exp.)", rr.loc["x", "b"], rr.loc["x", "se"], "{:.4f}"))
    mac("rewb", rr.loc["x", "b"], "{:.4f}"); mac("rewse", rr.loc["x", "se"], "{:.4f}"); mac("rewmean", d.chg.mean(), "{:.3f}")
    mac("npairs", f"{len(S):,}", None); mac("nrew", f"{n:,}", None)
    mac("npairsk", f"{(S.form == '10-K').sum():,}", None); mac("npairsq", f"{(S.form == '10-Q').sum():,}", None)
    rj2 = json.loads((OUT / "robustness_numbers.json").read_text())
    for ex, nm in [("10k", "ten"), ("wf", "w")]:
        for y, yl in [("lrv", "vol"), ("beta", "beta")]:
            fd = rj2[f"fake_{ex}_{y}"]; sc = 100 if y == "lrv" else 1; fm = "{:.1f}" if y == "lrv" else "{:.3f}"
            mac(f"fake{nm}{yl}sd", sc * fd["sd_b"], fm); mac(f"fake{nm}{yl}se", sc * fd["mean_se"], fm)
            mac(f"fake{nm}{yl}rej", 100 * fd["reject"], "{:.0f}")
    lines, last = [], None
    for grp, lab, b, se, fm in rows:
        if grp != last and last is not None:
            lines.append("\\midrule")
        lines.append(f"{grp if grp != last else ''} & {lab} & ${fm.format(b)}{star(b, se)}$ & $({fm.format(se)})$ \\\\")
        last = grp
    (TAB / "other.tex").write_text("\\begin{tabular}{llcc}\n\\toprule\n & Estimate & Coef. & s.e. \\\\\n\\midrule\n" +
                                   "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def table_filings():
    """Appendix: all lazy-prices variants, all obfuscation outcomes, and the filing-speed test."""
    lines = []
    for meas, fn, lab in [("cosine", "lazy_prices_portfolios.csv", "Cosine, word counts (main)"),
                          ("tfidf", "lazy_prices_portfolios_sim.csv", "Cosine, tf-idf"), ("jac", "lazy_prices_portfolios_sim_jac.csv", "Jaccard")]:
        P = pd.read_csv(OUT / fn, parse_dates=["month"]).dropna(subset=["mktrf"])
        X = P[["mktrf", "smb", "hml"]].values; post = P.post.values
        c = []
        for col in ["ls_ew", "ls_vw"]:
            pb, ps = hac(P[col].values[post == 0] * 100, X[post == 0])
            b, se = hac(P[col].values * 100, np.column_stack([post, X, X * post[:, None]]))
            a1, s1 = cell(pb[0], ps[0], 1, 2); a2, s2 = cell(b[1], se[1], 1, 2)
            c += [f"{a1} {s1}", f"{a2} {s2}"]
            if meas == "tfidf" and col == "ls_ew":
                mac("lazytfdiff", b[1], "{:.2f}"); mac("lazytfdiffse", se[1], "{:.2f}")
        lines.append(lab + " & " + " & ".join(c) + " \\\\")
    (TAB / "lazy.tex").write_text("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Equal-weighted} & \\multicolumn{2}{c}{Value-weighted} \\\\\n"
                                  "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nSimilarity measure & Before & After $-$ before & Before & After $-$ before \\\\\n\\midrule\n" +
                                  "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    O = pd.read_csv(OUT / "obfuscation.csv")
    names = {("lwords", "loss"): "Log words on loss", ("lwords", "dni"): "Log words on change in net income",
             ("cxshare", "loss"): "Complex-word share on loss", ("cxshare", "dni"): "Complex-word share on change in net income",
             ("dlwords", "decline"): "Change in log words on earnings decline", ("dlwords", "dni"): "Change in log words on change in net income"}
    lines = []
    for (y, nw), lab in names.items():
        c = []
        for smp in ["all", "10-K", "10-Q"]:
            r = O[(O["sample"] == smp) & (O.y == y) & (O.news == nw)].iloc[0]
            a, b = cell(r.b_news_post, r.se_news_post, 1, 4); c.append(f"{a} {b}")
        lines.append(lab + " & " + " & ".join(c) + " \\\\")
    (TAB / "obfus.tex").write_text("\\begin{tabular}{lccc}\n\\toprule\nOutcome on news $\\times$ Post & All filings & 10-K & 10-Q \\\\\n\\midrule\n" +
                                   "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    F = pd.read_csv(OUT / "filings_test.csv")
    lab = {"sacar01": "$|$CAR[0,1]$|$ / s.d.", "sacar220": "$|$CAR[2,20]$|$ / s.d.", "avol01": "Abnormal vol., days 0--1",
           "avol220": "Abnormal vol., days 2--20", "share01": "Share of variance in days 0--1"}
    lines = []
    for y, l in lab.items():
        c = []
        for sp in ["main", "placebo Dec2020"]:
            r = F[(F.spec == sp) & (F.y == y)]
            if len(r):
                a, b = cell(r.iloc[0].b, r.iloc[0].se, 1, 3); c.append(f"{a} {b}")
            else:
                c.append("")
        lines.append(l + " & " + " & ".join(c) + " \\\\")
    (TAB / "speed.tex").write_text("\\begin{tabular}{lcc}\n\\toprule\nOutcome & Complexity $\\times$ Post & Placebo (Dec 2020) \\\\\n\\midrule\n" +
                                   "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    r = F[(F.spec == "main") & (F.y == "sacar01")].iloc[0]; mac("speedb", r.b, "{:.3f}"); mac("speedse", r.se, "{:.3f}")
    r = F[(F.spec == "placebo Dec2020") & (F.y == "sacar01")].iloc[0]; mac("speedplac", r.b, "{:.3f}"); mac("speedplacse", r.se, "{:.3f}")
    mac("nspeed", f"{int(F.n.iloc[0]):,}", None)
    cc = json.loads((OUT / "coverage_check.json").read_text())
    mac("covbig", f"{cc['big_ciks']:,}", None); mac("covmiss", cc["missing_pre"], "{:.0f}")
    mac("covtrunc", cc["added_truncated_10k_filers"], "{:.0f}"); mac("covwadd", cc["wf_added_with_score"], "{:.0f}")
    mac("covwmiss", cc["missing_with_wf_score"], "{:.0f}"); mac("covwshare", 100 * cc["missing_wf_mcap_share"], "{:.0f}")
    c2 = json.loads((OUT / "coverage_v2.json").read_text())
    mac("covbig", f"{c2['big_ciks']:,}", None); mac("covmissv", c2["missing"], "{:.0f}")
    mac("covadded", c2["firms_added"], "{:.0f}"); mac("covaddedtn", c2["added_mcap_tn"], "{:.1f}")
    mac("covaddedshare", 100 * c2["added_mcap_tn"] / c2["sample_mcap_tn"], "{:.0f}"); mac("covorig", f"{c2['firms_original']:,}", None)
    mr = c2["missing_by_reason"]
    mac("covforeign", sum(v for k, v in mr.items() if k.startswith("foreign")), "{:.0f}")
    mac("covnotenk", sum(v for k, v in mr.items() if k.startswith("no 10-K")), "{:.0f}")
    mac("covsucc", sum(v for k, v in mr.items() if k.startswith("current CIK")), "{:.0f}")
    C = pd.read_csv(OUT / "coverage_check.csv")
    r = C[(C.y == "lrv") & (C.spec == "main")].iloc[0]; mac("covlrv", pct(r.b)); mac("covlrvse", pct(r.se))


def bh():
    """Benjamini-Hochberg at 5% across every coefficient shown in the tables (firm-clustered s.e.)."""
    from scipy import stats
    T = pd.DataFrame(TESTS, columns=["lab", "b", "se"])
    T = T.assign(_b=T.b.round(6), _s=T.se.round(6)).drop_duplicates(["_b", "_s"]).drop(columns=["_b", "_s"])
    T = T[T.se > 0]
    T["p"] = 2 * (1 - stats.norm.cdf((T.b / T.se).abs()))
    T = T.sort_values("p").reset_index(drop=True)
    m = len(T); T["crit"] = 0.05 * (np.arange(m) + 1) / m
    k = (T.p <= T.crit)[::-1].idxmax() if (T.p <= T.crit).any() else -1
    T["survives"] = T.index <= k
    T.to_csv(OUT / "bh_tests.csv", index=False)
    mac("bhm", m, "{:.0f}"); mac("bhk", int(T.survives.sum()), "{:.0f}"); mac("bhnom", int((T.p < 0.05).sum()), "{:.0f}")
    mac("bhpcut", float(T.loc[k, "p"]) if k >= 0 else 0.0, "{:.4f}")


def revision():
    """Post-hoc checks of 2026-12-08 (code/revision_checks.py; docs/amendment_2026-12-08_additions.md)."""
    T = pd.read_csv(OUT / "revision_checks.csv")
    rj = json.loads((OUT / "revision_numbers.json").read_text())
    g = lambda bl, y, sp: T[(T.block == bl) & (T.y == y) & (T.spec == sp)].iloc[0]
    for y, k in [("livol", "livol"), ("lsvol", "lsvol"), ("lsvol_ew", "lsvolew"), ("lsvol_rsp", "lsvolrsp"),
                 ("livol_ew", "livolew"), ("livol_rsp", "livolrsp")]:
        for sp, kk in [("main SIC2", ""), ("ext SIC2", "ext"), ("main none", "raw")]:
            r = g("split", y, sp); m = f"rv{kk}{k}"
            mac(m, pct(r.b)); mac(m + "se", pct(r.se))
            mac(m + "lo", pct(r.b - 1.96 * r.se)); mac(m + "hi", pct(r.b + 1.96 * r.se)); mac(m + "p", r.p, "{:.2f}")
    for k in ["spy", "ew", "rsp"]:
        mac(f"sysshare{k}", 100 * rj[f"sysshare_{k}"], "{:.0f}")
    for nm in ["pre", "post"]:
        j = rj[f"joint_{nm}"]
        pf = lambda v: f"={v:.2f}" if v >= 0.01 else (f"={v:.4f}".rstrip("0") if v >= 0.001 else "<0.001")
        mac(f"jt{nm}chi", j["chi2_firm"], "{:.1f}"); mac(f"jt{nm}df", j["df"], "{:.0f}")
        mac(f"jt{nm}p", pf(j["p_firm"]), None); mac(f"jt{nm}wf", pf(j["p_wild_firm"]), None)
        mac(f"jt{nm}wm", pf(j["p_wild_month"]), None)
    mac("jtnmonth", rj["joint_pre"]["G_month"], "{:.0f}")
    j = rj["joint_pre_equal"]; mac("jtpreeqp", f"={j['p_firm']:.2f}" if j["p_firm"] >= 0.001 else "<0.001", None)
    mac("jtpreeqdf", j["df"], "{:.0f}")
    mac("evpremean", pct(rj["pre_mean"])); mac("evpostmean", pct(rj["post4_mean"]))
    for win in ["main", "ext"]:
        for cl, ck in [("ticker", "firm"), ("sic2", "ind")]:
            w = rj[f"wild_{win}_{cl}"]; k = f"wild{win}{ck}"
            mac(k + "p", w["p"], "{:.2f}"); mac(k + "lo", pct(w["lo"])); mac(k + "hi", pct(w["hi"]))
    rr = rj["rr"]
    mac("rrtheta", pct(rr["theta"])); mac("rrse", pct(rr["se"])); mac("rrmzero", pct(rr["M0"]))
    for mb, k in [("0.0", "zero"), ("0.25", "quarter"), ("0.5", "half"), ("1.0", "one")]:
        mac(f"rrhi{k}", pct(rr["bounds"][mb][1])); mac(f"rrlo{k}", pct(rr["bounds"][mb][0]))
    mac("rrbreaksix", rr["bounds"]["Mbar_upper_0.026"], "{:.1f}"); mac("rrbreakseven", rr["bounds"]["Mbar_upper_0.07"], "{:.1f}")
    for y, k in [("lrv", "lrv"), ("rv", "rv"), ("livol", "livol"), ("lsvol", "lsvol")]:
        for sp, kk in [("firm+month, 2021-24, post>=2023", ""), ("SIC2xmonth+size, 2021-24, post>=2023", "ind")]:
            r = g("gandhi", y, sp); m = f"gd{k}{kk}"; sc = 100
            mac(m, sc * r.b); mac(m + "se", sc * r.se); mac(m + "hi", sc * (r.b + 1.96 * r.se)); mac(m + "lo", sc * (r.b - 1.96 * r.se))
    mac("gdmeanrv", 100 * rj["gandhi_mean_rv"], "{:.1f}")
    r = g("gandhi", "rv", "firm+month, 2021-24, post>=2023"); mac("gdrvpct", 100 * r.b / rj["gandhi_mean_rv"], "{:.1f}")
    mac("gdrvpctse", 100 * r.se / rj["gandhi_mean_rv"], "{:.1f}")
    mac("corrmeasind", rj["corr_measures_SIC2"], "{:.2f}")
    for win in ["main", "ext"]:
        for sp, kk in [("SIC2", ""), ("none", "raw")]:
            v = rj[f"iv_{win}_{sp}"]; k = f"iv{win}{kk}"
            mac(k, pct(v["b"])); mac(k + "se", pct(v["se"])); mac(k + "hi", pct(v["b"] + 1.96 * v["se"]))
            mac(k + "lo", pct(v["b"] - 1.96 * v["se"]))
            mac(k + "fs", v["pi"], "{:.2f}"); mac(k + "fsse", v["pi_se"], "{:.2f}"); mac(k + "F", v["F"], "{:.0f}")
    for sp, k in [("main", "unm"), ("ext", "unmext"), ("placebo Dec 2020", "unmplac")]:
        r = g("unmatched", "lrv", sp); mac(k, pct(r.b)); mac(k + "se", pct(r.se))
    # p-values for the BIG.AI table rows (raw, firm-clustered, two-sided)
    from scipy import stats
    R = pd.read_csv(OUT / "robustness_checks.csv")
    for bl, sp, k in [("grain", "none", "pgrainnone"), ("grain", "SIC1", "pgrainone"), ("grain", "SIC2", "pgraintwo"),
                      ("grain", "SIC3", "pgrainthree"), ("cluster", "ext firm", "pext"), ("size", "ext ge10bn", "pbigext"),
                      ("weighted", "ext w_cap", "pcapext"), ("size", "ext w_cap no top20", "pcapxtwext")]:
        r = R[(R.block == bl) & (R.exposure == "wf") & (R.y == "lrv") & (R.spec == sp)].iloc[0]
        p = 2 * (1 - stats.norm.cdf(abs(r.b / r.se))); mac(k, f"{p:.2f}" if p >= 0.01 else ("<0.01" if p >= 0.001 else "<0.001"), None)
    for sp, gl in [("none", "none"), ("SIC1", "one"), ("SIC3", "three")]:
        r = R[(R.block == "grain") & (R.exposure == "wf") & (R.y == "lrv") & (R.spec == sp)].iloc[0]
        mac(f"wgrain{gl}lo", pct(r.b - 1.96 * r.se)); mac(f"wgrain{gl}hi", pct(r.b + 1.96 * r.se))
    r = g("gandhi", "lrv", "firm+month, 2021-24, post>=2023")
    p = 2 * (1 - stats.norm.cdf(abs(r.b / r.se))); mac("pgd", f"{p:.2f}" if p >= 0.01 else ("<0.01" if p >= 0.001 else "<0.001"), None)
    r = R[(R.block == "weighted") & (R.exposure == "wf") & (R.y == "lrv") & (R.spec == "ext w_cap")].iloc[0]
    mac("wcapextlo", pct(r.b - 1.96 * r.se))
    r = R[(R.block == "cluster") & (R.exposure == "wf") & (R.y == "lrv") & (R.spec == "ext SIC2")].iloc[0]
    mac("wextindhi", pct(r.b + 1.96 * r.se)); mac("wextindse", pct(r.se))
    for sp, k in [("ext firm", "wmdeext"), ("ext SIC2", "wmdeextind")]:
        r = R[(R.block == "cluster") & (R.exposure == "wf") & (R.y == "lrv") & (R.spec == sp)].iloc[0]; mac(k, 2.8 * pct(r.se))
    mac("nfmwmain", f"{int(R[(R.block == 'cluster') & (R.exposure == 'wf') & (R.y == 'lrv') & (R.spec == 'main firm')].n.iloc[0]):,}", None)
    mac("nfmwext", f"{int(R[(R.block == 'cluster') & (R.exposure == 'wf') & (R.y == 'lrv') & (R.spec == 'ext firm')].n.iloc[0]):,}", None)
    # implied minus observed SPY-RSP beta gap, 2025-26, workforce; s.e. treats the two errors as independent (approximation)
    a = R[(R.block == "fixedload") & (R.exposure == "wf") & (R.y == "syn_diff") & (R.spec == "2025-26")].iloc[0]
    o = R[(R.block == "beta") & (R.exposure == "wf") & (R.y == "spy_rsp") & (R.spec == "2025-26 firm")].iloc[0]
    dd, ds = a.b - o.b, float(np.hypot(a.se, o.se))
    mac("gapdiff", dd, "{:.3f}"); mac("gapdiffse", ds, "{:.3f}"); mac("gapdiffz", dd / ds, "{:.1f}")


def main():
    f, g, M = samples()
    table_sample(f, g, M)
    table_main(M)
    fig_events()
    table_beta()
    table_quint()
    other_tests()
    table_filings()
    bh()
    revision()
    (PAP / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    print("\n".join(f"{k} = {v}" for k, v in N.items()))


if __name__ == "__main__":
    main()
