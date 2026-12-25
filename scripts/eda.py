"""Figures and tables that describe the data: volume, labels, exclusions, creators, early activity and the graph.

Reads tokens.parquet, features_<t>s.parquet and token_graph_<t>s.npz from data/processed/<PROC_OUT>/ and writes
PNG and PDF figures, one CSV per figure to experiments/eda/<lang>/. No model is trained.

- Volume, labels and exclusions cover every created day of the development data (10-27 Aug).
- Relations between a feature and survival (creators, early buyers, neighbors) use the train range only, so the
  figures cannot suggest a choice based on validation or test labels.
- The final test period is refused: the script stops when a token was created there.
- Intervals are 95% bootstrap intervals over creation hours (tokens of one hour are not independent).

Example:
    PROC_OUT=dev python -m scripts.eda            # English labels; --lang vi for Vietnamese
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.config import CHECKPOINTS, EXPERIMENTS, GAPLATE_MAX_MIN, OUT, SPLITS
from src.lock import require_unlock

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
DAY, HOUR, B = 86_400, 3_600, 1000
VI = False


def tr(en: str, vi: str) -> str:
    return vi if VI else en


def ts(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp())


def in_split(created: pd.Series, name: str) -> pd.Series:
    lo, hi = SPLITS[name]
    return (created >= ts(lo)) & (created < ts(hi))


def split_name(name: str) -> str:
    return {"train": tr("Train", "Huấn luyện"), "val": tr("Validation", "Kiểm định"),
            "test": tr("Development test", "Test phát triển")}[name]


def rate_ci(y: np.ndarray, hours: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Share of y = 1 and its 95% bootstrap interval over creation hours."""
    g = pd.DataFrame({"y": y, "h": hours}).groupby("h").y.agg(["sum", "size"]).to_numpy(float)
    if len(g) == 0:
        return (np.nan,) * 3
    pick = np.random.default_rng(seed).integers(0, len(g), (B, len(g)))
    s = g[pick].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return g[:, 0].sum() / g[:, 1].sum(), lo, hi


def by_group(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """Survival share per category of `col` (kept in category order)."""
    rows = []
    for g in d[col].cat.categories:
        x = d[d[col] == g]
        rows.append((g, len(x), int(x.label.sum()), *rate_ci(x.label.to_numpy(), (x.created_ts // HOUR).to_numpy())))
    return pd.DataFrame(rows, columns=["group", "tokens", "survivors", "rate", "lo", "hi"])


def style(ax, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis=grid, color=GRID, lw=.8)
    ax.set_axisbelow(True)


def thousands(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0"))


def save(fig, table: pd.DataFrame, name: str, out) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    table.replace("\n", " ", regex=True).to_csv(out / f"{name}.csv", index=False)
    print(f"\n## {name}\n{table.to_string(index=False)}", flush=True)


def rate_bars(ax, t: pd.DataFrame, base: float, color=BLUE):
    x = np.arange(len(t))
    ax.bar(x, t.rate, width=.56, color=color)
    ax.errorbar(x, t.rate, yerr=[t.rate - t.lo, t.hi - t.rate], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, r in enumerate(t.itertuples()):
        ax.annotate(f"{r.rate:.1%}", (i, r.hi), (0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK,
                    zorder=5, bbox={"fc": "white", "ec": "none", "pad": .6})
    ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=0)
    ax.text(1.01, base, tr(f"all: {base:.1%}", f"chung: {base:.1%}"), fontsize=8, color=MUTED, va="center",
            transform=ax.get_yaxis_transform())
    ax.set_xticks(x, [f"{g}\n{n:,}" for g, n in zip(t.group, t.tokens)], fontsize=8)
    ax.set_xlim(-.6, len(t) - .4)
    ax.set_ylim(0, max(t.hi.max(), base) * 1.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style(ax)


def fig_daily(tok, out):
    d = tok.assign(day=tok.created_ts // DAY)
    g = d.groupby("day").agg(tokens=("label", "size"), excluded=("exclude", "sum")).reset_index()
    kept = d[~d.exclude]
    ci = {k: rate_ci(x.label.to_numpy(), (x.created_ts // HOUR).to_numpy()) for k, x in kept.groupby("day")}
    g["rate"], g["lo"], g["hi"] = zip(*[ci.get(k, (np.nan,) * 3) for k in g.day])
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"hspace": .32})
    for name in SPLITS:
        lo, hi = ts(SPLITS[name][0]) // DAY, ts(SPLITS[name][1]) // DAY
        for ax in (a, b):
            ax.axvspan(lo - .5 + .03, hi - .5 - .03, color=BAND, zorder=0, lw=0)
        a.text((lo + hi - 1) / 2, 1.0, split_name(name), transform=a.get_xaxis_transform(), ha="center", va="bottom",
               fontsize=8, color=MUTED)
    a.bar(g.day, g.tokens, width=.62, color=BLUE)
    thousands(a)
    a.set_title(tr("Tokens created per day", "Số token tạo mỗi ngày"), loc="left", fontsize=10, pad=17)
    b.plot(g.day, g.rate, color=ORANGE, lw=2, marker="o", ms=5, mec="white", mew=1)
    b.fill_between(g.day, g.lo, g.hi, color=ORANGE, alpha=.15, lw=0)
    b.set_ylim(0, None)
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.set_title(tr("Share of tokens that survive 24 h (excluded tokens left out)",
                   "Tỉ lệ token sống qua 24 giờ (không tính token bị loại)"), loc="left", fontsize=10)
    b.set_xticks(g.day, [pd.Timestamp(k * DAY, unit="s").strftime("%d/%m" if VI else "%d") for k in g.day],
                 fontsize=7.5 if VI else 9)
    b.set_xlabel(tr("Creation day, August 2026 (UTC)", "Ngày tạo, tháng 8/2026 (UTC)"), color=MUTED, fontsize=9)
    style(a), style(b)
    save(fig, g.assign(day=[str(pd.Timestamp(k * DAY, unit="s").date()) for k in g.day]), "01_daily", out)


def fig_outcomes(tok, out):
    k = tok[~tok.exclude]
    kinds = [(tr("Graduated within 24 h", "Lên sàn trong 24 giờ"), k.grad_24h, BLUE),
             (tr("Survived without graduating", "Sống, không lên sàn"), (k.label == 1) & ~k.grad_24h, AQUA),
             (tr("Drained in hour 1", "Bị rút cạn giờ đầu"), k.drained_1h & (k.label == 0), ORANGE),
             (tr("Died without a drain", "Chết dần, không bị rút cạn"), ~k.drained_1h & (k.label == 0), YELLOW)]
    rows = []
    for name in SPLITS:
        m = in_split(k.created_ts, name)
        rows += [(name, lab, int((v & m).sum()), (v & m).sum() / m.sum()) for lab, v, _ in kinds]
    t = pd.DataFrame(rows, columns=["split", "outcome", "tokens", "share"])
    fig, ax = plt.subplots(figsize=(8, 2.3))
    for i, name in enumerate(SPLITS):
        left = 0
        for lab, _, c in kinds:
            s = t[(t.split == name) & (t.outcome == lab)].share.iloc[0]
            ax.barh(i, s, left=left, height=.46, color=c, edgecolor="white", lw=1.5, label=lab if i == 0 else None)
            if s > .05:
                ax.text(left + s / 2, i, f"{s:.1%}", ha="center", va="center", fontsize=8.5, color=INK)
            left += s
        alive = t[(t.split == name)].share.iloc[:2].sum()
        ax.text(1.01, i, tr(f"survive {alive:.1%}", f"sống {alive:.1%}"), va="center", fontsize=8.5, color=INK)
    n = [int(in_split(k.created_ts, s).sum()) for s in SPLITS]
    ax.set_yticks(range(3), [f"{split_name(s)}\n{c:,}" for s, c in zip(SPLITS, n)], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, handlelength=1)
    style(ax, "x")
    save(fig, t, "02_outcomes", out)


def fig_exclusions(tok, out):
    why = np.select([tok.gap1h_min > 0, tok.gaplate_min >= GAPLATE_MAX_MIN, tok.grad_5s, tok.exclude],
                    ["gap1h", "gaplate", "grad5s", "quote"], "kept")
    assert ((why != "kept") == tok.exclude).all(), "exclusion reasons do not match the exclude column"
    names = {"gap1h": (tr("Trade gap in hour 1", "Hở dữ liệu trong giờ đầu"), BLUE),
             "gaplate": (tr(f"{GAPLATE_MAX_MIN}+ min of gaps in hours 1-24", f"Hở từ {GAPLATE_MAX_MIN} phút, giờ 1–24"), ORANGE),
             "quote": (tr("Not quoted in SOL", "Không định giá bằng SOL"), AQUA),
             "grad5s": (tr("Graduated within 5 s", "Lên sàn trong 5 giây"), YELLOW)}
    d = pd.DataFrame({"day": tok.created_ts // DAY, "why": why})
    t = d.groupby(["day", "why"]).size().unstack(fill_value=0).reindex(columns=[*names, "kept"], fill_value=0)
    share = t.div(t.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 2.7))
    base = np.zeros(len(t))
    for c, (lab, col) in names.items():
        ax.bar(t.index, share[c], bottom=base, width=.62, color=col, edgecolor="white", lw=.8, label=lab)
        base += share[c].to_numpy()
    for x, v in zip(t.index, base):
        if v >= .05:
            ax.text(x, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(t.index, [pd.Timestamp(k * DAY, unit="s").strftime("%d/%m" if VI else "%d") for k in t.index],
                  fontsize=7.5 if VI else 9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(tr("Creation day, August 2026 (UTC)", "Ngày tạo, tháng 8/2026 (UTC)"), color=MUTED, fontsize=9)
    ax.set_ylabel(tr("Share of tokens excluded", "Tỉ lệ token bị loại"), color=MUTED, fontsize=9)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, handlelength=1)
    style(ax)
    t.index = [str(pd.Timestamp(k * DAY, unit="s").date()) for k in t.index]
    save(fig, t.reset_index(names="day"), "03_exclusions", out)


def fig_checkpoints(feats, out):
    rows = []
    for t, f in feats.items():
        for name in SPLITS:
            m = in_split(f.created_ts, name) & ~f.exclude
            o = m & (f.open_t == 1)
            rows.append((name, t, int(m.sum()), int(o.sum()), o.sum() / m.sum(), f.label[o].mean()))
    d = pd.DataFrame(rows, columns=["split", "t", "tokens", "open", "open_share", "survivor_share"])
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7), gridspec_kw={"wspace": .28})
    x = np.arange(len(feats))
    for ax, col, title in zip(axes, ["open_share", "survivor_share"],
                              [tr("Tokens still open at the checkpoint", "Token còn mở tại mốc chấm"),
                               tr("Survivors among open tokens", "Tỉ lệ sống trong số token còn mở")]):
        for name, c in zip(SPLITS, (BLUE, ORANGE, AQUA)):
            ax.plot(x, d[d.split == name][col], color=c, lw=2, marker="o", ms=6, mec="white", mew=1, label=split_name(name))
        ax.set_xticks(x, [f"{t} s" for t in feats])
        ax.set_ylim(0, 1 if col == "open_share" else None)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, loc="left", fontsize=10)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    save(fig, d, "04_checkpoints", out)


def fig_creators(f0, out):
    d = f0[in_split(f0.created_ts, "train") & ~f0.exclude & (f0.open_t == 1)].copy()
    d["made"] = pd.cut(d.cr_prev_5d, [-1, 0, 1, 4, 19, 99, np.inf], labels=["0", "1", "2–4", "5–19", "20–99", "100+"])
    none = tr("none\nknown", "chưa\nbiết")
    r = pd.cut(d.cr_prev_drain_rate, [-1, .25, .5, .75, .9999, 1], labels=["0–25%", "25–50%", "50–75%", "75–99%", "100%"])
    d["drain"] = r.cat.add_categories([none]).fillna(none).cat.reorder_categories([none, *r.cat.categories])
    a, b = by_group(d, "made"), by_group(d, "drain")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3), gridspec_kw={"wspace": .36})
    rate_bars(ax, a, d.label.mean())
    rate_bars(bx, b, d.label.mean())
    ax.set_title(tr("By tokens the creator made in the last 5 days", "Theo số token ví tạo đã làm trong 5 ngày trước"), loc="left", fontsize=10)
    bx.set_title(tr("By share of those tokens that were drained", "Theo tỉ lệ token trước đó bị rút cạn"), loc="left", fontsize=10)
    ax.set_ylabel(tr("Survival share, train", "Tỉ lệ sống, tập huấn luyện"), color=MUTED, fontsize=9)
    save(fig, pd.concat([a.assign(panel="made"), b.assign(panel="drain")]), "05_creators", out)


def fig_buyers(feats, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3), gridspec_kw={"wspace": .36})
    tabs = []
    for ax, t in zip(axes, (30, 300)):
        f = feats[t]
        d = f[in_split(f.created_ts, "train") & ~f.exclude & (f.open_t == 1)].copy()
        d["b"] = pd.cut(d.n_wallets_other, [-1, 0, 2, 9, 29, 99, np.inf], labels=["0", "1–2", "3–9", "10–29", "30–99", "100+"])
        g = by_group(d, "b")
        rate_bars(ax, g, d.label.mean())
        ax.set_title(tr(f"First {t} s", f"{t} giây đầu"), loc="left", fontsize=10)
        ax.set_xlabel(tr("Wallets other than the creator that traded, and tokens in each group",
                         "Số ví khác ví tạo đã giao dịch, và số token mỗi nhóm"), color=MUTED, fontsize=8.5)
        tabs.append(g.assign(t=t))
    axes[0].set_ylabel(tr("Survival share, train", "Tỉ lệ sống, tập huấn luyện"), color=MUTED, fontsize=9)
    save(fig, pd.concat(tabs), "06_early_wallets", out)


def load_graph(t):
    g = np.load(OUT / f"token_graph_{t}s.npz", allow_pickle=True)
    n = len(g["mint"])
    return g["mint"], sp.csr_matrix((g["w"], (g["dst"], g["src"])), shape=(n, n))


def fig_graph(feats, out):
    """Earlier tokens linked to a token, and survival by the known outcomes of these neighbors."""
    from src.models.label_feats import known_split, rowsum
    rows, near = [], None
    for t, f in feats.items():
        mints, A = load_graph(t)
        d = f.set_index("mint").loc[mints].reset_index()
        deg = np.diff(A.indptr)
        m = (in_split(d.created_ts, "train") & ~d.exclude & (d.open_t == 1)).to_numpy()
        q = np.percentile(deg[m], [25, 50, 75, 90])
        rows.append((t, int(m.sum()), A.nnz, (deg[m] > 0).mean(), *q))
        if t == 60:
            W = known_split(A, mints)
            g, k = rowsum(W["good"])[m], sum(rowsum(W[c]) for c in ("good", "bad", "dead"))[m]
            near = d[m].assign(known=k, good=np.where(k > 0, g / np.maximum(k, 1e-12), np.nan))
        del A
    deg_t = pd.DataFrame(rows, columns=["t", "train_tokens", "edges_all", "linked_share", "p25", "median", "p75", "p90"])
    none = tr("none\nknown", "chưa\nbiết")
    r = pd.cut(near.good, [-1, 0, .1, .25, .5, 1], labels=["0%", ">0–10%", "10–25%", "25–50%", "50–100%"])
    near["g"] = r.cat.add_categories([none]).fillna(none).cat.reorder_categories([none, *r.cat.categories])
    b = by_group(near, "g")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3), gridspec_kw={"wspace": .3, "width_ratios": [1, 1.5]})
    x = np.arange(len(deg_t))
    ax.vlines(x, deg_t.p25, deg_t.p75, color=BLUE, lw=8, alpha=.35)
    ax.plot(x, deg_t["median"], "o", color=BLUE, ms=8, mec="white", mew=1.5)
    for i, r_ in enumerate(deg_t.itertuples()):
        ax.text(i + .16, r_.median, f"{r_.median:.0f}", va="center", fontsize=9, color=INK)
    ax.set_xticks(x, [f"{t} s" for t in deg_t.t])
    ax.set_xlim(-.5, len(x) - .4)
    ax.set_ylim(0, None)
    ax.set_title(tr("Earlier tokens linked to a token\n(median, middle 50%)", "Số token cũ nối với một token\n(trung vị, 50% ở giữa)"),
                 loc="left", fontsize=10)
    style(ax)
    rate_bars(bx, b, near.label.mean())
    bx.set_title(tr("Survival by share of survivors among\nneighbors with a known outcome (60 s)",
                    "Tỉ lệ sống theo phần token sống trong số\nhàng xóm đã biết kết cục (60 s)"), loc="left", fontsize=10)
    save(fig, b, "07_graph", out)
    deg_t.to_csv(out / "07_graph_degree.csv", index=False)
    print(deg_t.to_string(index=False))


def main() -> None:
    global VI
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lang", choices=["en", "vi"], default="en")
    ap.add_argument("--no-graph", action="store_true", help="skip the figure that reads the token graph")
    a = ap.parse_args()
    VI = a.lang == "vi"
    out = EXPERIMENTS / "eda" / a.lang
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.titlecolor": INK,
                         "pdf.fonttype": 42})
    tok = pd.read_parquet(OUT / "tokens.parquet", columns=["created_ts", "label", "exclude", "grad_24h", "grad_5s",
                                                           "drained_1h", "gap1h_min", "gaplate_min"])
    require_unlock(tok.created_ts.min(), tok.created_ts.max() + 1, False, "the EDA")
    cols = ["mint", "created_ts", "label", "exclude", "open_t", "n_wallets_other", "cr_prev_5d", "cr_prev_drain_rate"]
    feats = {t: pd.read_parquet(OUT / f"features_{t}s.parquet", columns=cols) for t in CHECKPOINTS}
    fig_daily(tok, out)
    fig_outcomes(tok, out)
    fig_exclusions(tok, out)
    fig_checkpoints(feats, out)
    fig_creators(feats[0], out)
    fig_buyers(feats, out)
    if not a.no_graph:
        fig_graph(feats, out)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
