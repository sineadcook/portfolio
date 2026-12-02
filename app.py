"""DS 201 - Crisis Portfolio Optimizer.

Reads the three result files saved by Preliminary_Code.ipynb:
    data/portfolio_returns.csv   monthly returns of each strategy + mktrf + rf
    data/metrics.csv             full-sample performance / CAPM table
    data/correlations.csv        avg stock-to-stock correlation, normal vs crash
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crisis Portfolio Optimizer", layout="wide")

DATA = Path(__file__).parent / "data"
STRATS = ["Low Volatility", "High Dividend", "Value", "All S&P 500"]
BENCH = "All S&P 500"
CRASHES = {
    "Dot-Com": ("2000-03", "2002-10"),
    "Financial Crisis": ("2007-10", "2009-03"),
    "COVID": ("2020-02", "2020-03"),
}
PRESETS = {
    "100% S&P 500 (baseline)": {"All S&P 500": 1.0},
    "50% Low Vol / 50% Value": {"Low Volatility": .5, "Value": .5},
    "50% Low Vol / 50% High Div": {"Low Volatility": .5, "High Dividend": .5},
    "50% Low Vol / 50% S&P 500": {"Low Volatility": .5, "All S&P 500": .5},
    "70% S&P 500 / 30% Low Vol": {"All S&P 500": .7, "Low Volatility": .3},
    "Low Vol / High Div / Value": {"Low Volatility": 1/3, "High Dividend": 1/3, "Value": 1/3},
    "All four (25% each)": {s: .25 for s in STRATS},
    "50% High Div / 50% Value": {"High Dividend": .5, "Value": .5},
}

# ---------- project info (EDIT THESE) ----------
TEAM = ["Tyler Mahaffey", "[Name 2]", "[Name 3]"]
COURSE = "DS 201, Lafayette College"


# ---------- data + math ----------
@st.cache_data
def load(version):  # version changes when the CSVs change, so new pushes aren't served from cache
    port = pd.read_csv(DATA / "portfolio_returns.csv", index_col=0)
    port.index = pd.PeriodIndex(port.index, freq="M")
    metrics = pd.read_csv(DATA / "metrics.csv", index_col=0)
    corr = pd.read_csv(DATA / "correlations.csv", index_col=0)
    return port, metrics, corr


def summarize(R, rf):
    """R: one column per portfolio, monthly decimal returns, no missing values.
    Same formulas as the notebook (geometric annual return, annualized Sharpe)."""
    growth = (1 + R).cumprod()
    excess = R.sub(rf, axis=0)
    out = pd.DataFrame({
        "Return (%/yr)": (growth.iloc[-1] ** (12 / len(R)) - 1) * 100,
        "Volatility (%/yr)": R.std() * np.sqrt(12) * 100,
        "Sharpe": excess.mean() / excess.std() * np.sqrt(12),
        "Max Drawdown (%)": (growth / growth.cummax() - 1).min() * 100,
    })
    for name, (a, b) in CRASHES.items():
        w = R.loc[a:b]
        if len(w) == 0:  # crisis is outside the selected years
            out[f"{name} Return (%)"] = np.nan
            out[f"{name} Drawdown (%)"] = np.nan
            continue
        g = np.vstack([np.ones(w.shape[1]), (1 + w.values).cumprod(axis=0)])  # start each window at $1
        out[f"{name} Return (%)"] = (g[-1] - 1) * 100
        out[f"{name} Drawdown (%)"] = (g / np.maximum.accumulate(g, axis=0) - 1).min(axis=0) * 100
    out["Worst Crisis Drawdown (%)"] = out[[f"{c} Drawdown (%)" for c in CRASHES]].min(axis=1)
    return out


@st.cache_data
def grid_search(R, rf):
    """Every mix of the four strategies in 5% steps (1,771 portfolios)."""
    combos = np.array([(a, b, c, 20 - a - b - c)
                       for a in range(21) for b in range(21 - a) for c in range(21 - a - b)]) / 20
    mixes = pd.DataFrame(R[STRATS].values @ combos.T, index=R.index)
    res = summarize(mixes, rf)
    res[STRATS] = combos
    return res


def label(w):
    return " / ".join(f"{v:.0%} {s}" for s, v in w.items() if v > 0)


# ---------- slider state ----------
for s in STRATS:
    st.session_state.setdefault(f"w_{s}", 25)


def set_weights(w):
    for s in STRATS:
        st.session_state[f"w_{s}"] = int(round(w.get(s, 0) * 20)) * 5


def apply_preset():
    if st.session_state.preset:
        set_weights(PRESETS[st.session_state.preset])


# ---------- load ----------
try:
    version = tuple((DATA / f).stat().st_mtime for f in
                    ["portfolio_returns.csv", "metrics.csv", "correlations.csv"])
    port, metrics, corr = load(version)
except FileNotFoundError as e:
    st.error(f"Missing data file: {e.filename}. Run Preliminary_Code.ipynb so it writes "
             "portfolio_returns.csv, metrics.csv and correlations.csv into the repo's data/ folder.")
    st.stop()

# ---------- sidebar ----------
st.sidebar.header("Settings")
years = sorted(port.index.year.unique())
y0, y1 = st.sidebar.select_slider("Years", options=years, value=(years[0], years[-1]))
log_scale = st.sidebar.checkbox("Log scale on growth charts", value=True)
st.sidebar.caption("Crisis windows: " + "; ".join(f"{k} {a} to {b}" for k, (a, b) in CRASHES.items()))

view = port[(port.index.year >= y0) & (port.index.year <= y1)]
opt = view.dropna(subset=STRATS)  # months where all four strategies have returns

st.title("Crisis Portfolio Optimizer")
st.caption("Mix our low-volatility, high-dividend, value and full-market portfolios (top 20% each December, "
           "held the next year, equal-weighted) and see how the blend holds up in market crashes.")

tab0, tab1, tab2, tab3 = st.tabs(["Project Overview", "Portfolio Optimizer",
                                  "Strategy Performance", "Correlations"])


# =====================================================================
def render_overview():
    # Full-sample numbers (ignore the sidebar year filter so the overview is stable)
    full = port.dropna(subset=STRATS)
    S_full = summarize(full[STRATS], full.rf)

    st.header("Crisis Portfolio Optimizer")
    st.markdown(f"**Team:** {', '.join(TEAM)}  \n{COURSE}")

    # 3. Problem statement
    st.subheader("Problem Statement")
    st.markdown(
        "Investors often hold a diversified stock portfolio, only to watch it fall sharply in a crash "
        "because stocks tend to move together when markets panic. **Can tilting toward low-volatility, "
        "high-dividend, or value stocks reduce losses during major crises (Dot-Com, Financial Crisis, "
        "COVID) without giving up too much long-run return?** This app lets you build a blend of "
        "strategies, see how it behaved in each crash, and search for the best mix."
    )

    # 4. Data sources
    st.subheader("Data Sources")
    st.markdown(
        "- **Source:** [describe, e.g., CRSP/Compustat via WRDS for stock returns; Kenneth French Data "
        "Library for `mktrf` and `rf`]\n"
        f"- **Coverage:** {full.index[0]} to {full.index[-1]} ({len(full)} months with all four strategies), "
        "monthly returns\n"
        "- **Strategies:** each December we rank S&P 500 stocks and take the top 20% on low volatility, "
        "dividend yield, or value; hold for the next year, equal-weighted. 'All S&P 500' is the benchmark."
    )
    with st.expander("Key characteristics"):
        st.markdown(
            f"- Monthly frequency, {len(full)} months of strategy returns\n"
            "- Variables: strategy returns, market excess return (`mktrf`), risk-free rate (`rf`)\n"
            "- Stock universe: [N] S&P 500 stocks over the sample\n"
            "- Three crisis windows defined by hand (see sidebar)"
        )
    with st.expander("Limitations"):
        st.markdown(
            "- **Survivorship bias:** [does the data include delisted firms?]\n"
            "- **Hindsight:** the optimizer picks the best mix on the same data it is judged on (in-sample)\n"
            "- Only three crises, so conclusions rest on a small number of events\n"
            "- Ignores transaction costs, taxes, and rebalancing frictions\n"
            "- Crisis windows were chosen by us, and results are sensitive to the exact dates"
        )
    with st.expander("Ethical considerations"):
        st.markdown(
            "- Educational project, **not financial advice**; past performance does not predict future results\n"
            "- Risk of overconfidence: a backtested 'optimal' mix can mislead users\n"
            "- Data licensing and proper attribution of [source]\n"
            "- No personal data is used"
        )

    # 5. Approach
    st.subheader("Analysis and Modeling Approach")
    st.markdown(
        "1. Built four equal-weighted strategy portfolios from stock-level data (`Preliminary_Code.ipynb`)\n"
        "2. Computed annualized return, volatility, Sharpe ratio, max drawdown, and CAPM alpha/beta\n"
        "3. Measured performance and drawdown inside each crash window\n"
        "4. Compared average stock-to-stock correlation in normal vs. crash periods\n"
        "5. Built an interactive optimizer that grid-searches all 1,771 mixes (5% steps) against a chosen goal"
    )

    # 6. Results
    st.subheader("Results and Key Insights")

    findings = []
    for name in CRASHES:
        col = f"{name} Drawdown (%)"
        d = S_full[col].dropna()
        if len(d):
            best, worst = d.idxmax(), d.idxmin()
            findings.append(
                f"**{name}:** {best} held up best (max drawdown {d[best]:.1f}%), while {worst} fell the "
                f"most ({d[worst]:.1f}%). The S&P 500 fell {S_full.loc[BENCH, col]:.1f}%."
            )
    sh = S_full["Sharpe"]
    findings.append(f"**Risk-adjusted return:** {sh.idxmax()} had the highest full-sample Sharpe ratio "
                    f"({sh.max():.2f}) vs. {sh[BENCH]:.2f} for the S&P 500.")
    for f in findings:
        st.markdown(f"- {f}")
    st.markdown(
        "- [Add: what the correlation table shows about diversification in crashes]\n"
        "- [Add: what the optimizer suggests, and the trade-off between crash protection and return]\n"
        "- [Add: main caveat / takeaway]"
    )

    st.markdown("**Growth of $1 by strategy**")
    g = (1 + full[STRATS]).cumprod()
    g.index = g.index.to_timestamp()
    figA, axA = plt.subplots(figsize=(11, 4.5))
    g.plot(ax=axA, logy=True)
    for a, b in CRASHES.values():
        axA.axvspan(pd.Timestamp(a), pd.Period(b, "M").to_timestamp(how="end"), color="grey", alpha=0.2)
    axA.set_ylabel("Growth of $1 (log scale)")
    axA.set_xlabel("")
    axA.set_title("Grey = crisis windows")
    st.pyplot(figA)

    st.markdown("**Maximum drawdown in each crisis (%)**")
    dd_cols = [f"{c} Drawdown (%)" for c in CRASHES]
    dd = S_full[dd_cols].copy()
    dd.columns = list(CRASHES)
    figB, axB = plt.subplots(figsize=(11, 4))
    dd.plot.bar(ax=axB, rot=0)
    axB.set_ylabel("Max drawdown (%)")
    axB.axhline(0, color="black", lw=0.8)
    st.pyplot(figB)

    st.markdown("**Full-sample performance**")
    st.dataframe(S_full[["Return (%/yr)", "Volatility (%/yr)", "Sharpe", "Max Drawdown (%)",
                         "Worst Crisis Drawdown (%)"]].style.format("{:.2f}", na_rep="n/a"),
                 width="stretch")

    st.markdown("**Do stocks move together more in crashes?**")
    st.dataframe(corr.style.format("{:.3f}"), width="stretch")


with tab0:
    render_overview()


# =====================================================================
def render_optimizer():
    if len(opt) < 24:
        st.warning("Pick a wider year range: at least 2 years of data are needed.")
        return

    st.subheader("1. Choose your allocation")
    st.selectbox("Start from a preset (optional)", list(PRESETS), index=None,
                 placeholder="Pick a preset or move the sliders", key="preset", on_change=apply_preset)
    cols = st.columns(4)
    raw = {s: c.slider(s, 0, 100, step=5, key=f"w_{s}", format="%d%%") for s, c in zip(STRATS, cols)}
    total = sum(raw.values())
    if total == 0:
        st.warning("Set at least one weight above 0%.")
        return
    weights = {s: v / total for s, v in raw.items()}
    if total != 100:
        st.caption(f"Sliders add to {total}%, so they're rescaled to 100%: {label(weights)}")

    mine = opt[STRATS] @ pd.Series(weights)[STRATS]
    both = pd.DataFrame({"Your mix": mine, "100% S&P 500": opt[BENCH]})
    S = summarize(both, opt.rf)
    you, sp = S.loc["Your mix"], S.loc["100% S&P 500"]

    st.subheader(f"2. How it did, {opt.index[0].year}-{opt.index[-1].year}")
    m = st.columns(5)
    for col, key, fmtstr, better in [
        (m[0], "Return (%/yr)", "{:.2f}%", "normal"),
        (m[1], "Volatility (%/yr)", "{:.2f}%", "inverse"),
        (m[2], "Sharpe", "{:.2f}", "normal"),
        (m[3], "Max Drawdown (%)", "{:.1f}%", "normal"),
        (m[4], "Worst Crisis Drawdown (%)", "{:.1f}%", "normal"),
    ]:
        if pd.isna(you[key]):
            col.metric(key, "n/a")
        else:
            col.metric(key, fmtstr.format(you[key]), f"{you[key] - sp[key]:+.2f} vs S&P 500",
                       delta_color=better)

    st.markdown("**In the crisis windows**")
    crisis = pd.DataFrame({
        "Window": [f"{a} to {b}" for a, b in CRASHES.values()],
        "Your mix: return": [you[f"{c} Return (%)"] for c in CRASHES],
        "S&P 500: return": [sp[f"{c} Return (%)"] for c in CRASHES],
        "Your mix: max drawdown": [you[f"{c} Drawdown (%)"] for c in CRASHES],
        "S&P 500: max drawdown": [sp[f"{c} Drawdown (%)"] for c in CRASHES],
    }, index=list(CRASHES))
    st.dataframe(crisis.style.format("{:.1f}%", subset=crisis.columns[1:], na_rep="outside years"),
                 width="stretch")
    st.caption("Drawdown = the biggest fall from a high point during the window. A crisis shows "
               "'outside years' if your year range doesn't cover it.")

    growth = 10000 * (1 + both).cumprod()
    under = (growth / growth.cummax() - 1) * 100
    growth.index = under.index = growth.index.to_timestamp()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    growth.plot(ax=ax1, logy=log_scale, color=["tab:blue", "black"], lw=1.6)
    ax1.set_ylabel("Value of $10,000")
    ax1.set_title("Growth of $10,000 (grey = crisis windows)")
    for name, c in [("Your mix", "tab:blue"), ("100% S&P 500", "black")]:
        ax2.plot(under.index, under[name], color=c, lw=1.2, label=name)
    ax2.fill_between(under.index, under["Your mix"], 0, color="tab:blue", alpha=0.15)
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left")
    for ax in (ax1, ax2):
        for a, b in CRASHES.values():
            ax.axvspan(pd.Timestamp(a), pd.Period(b, "M").to_timestamp(how="end"), color="grey", alpha=0.2)
    ax2.set_xlabel("")
    fig.tight_layout()
    st.pyplot(fig)

    # ---------- optimizer ----------
    st.subheader("3. Let the optimizer search for you")
    st.caption("Tests every mix of the four strategies in 5% steps (1,771 portfolios) over the selected years.")
    c1, c2 = st.columns(2)
    goal = c1.selectbox("Goal", ["Highest Sharpe ratio", "Highest return", "Lowest volatility",
                                 "Smallest worst-crisis drawdown"])
    use_limit = c2.checkbox("Cap crisis losses")
    limit = c2.slider("Worst crisis drawdown no worse than", -80, 0, -40, step=5, format="%d%%",
                      disabled=not use_limit)

    G = grid_search(opt[STRATS], opt.rf)
    cand = G[G["Worst Crisis Drawdown (%)"] >= limit] if use_limit else G
    sort_col, ascending = {
        "Highest Sharpe ratio": ("Sharpe", False),
        "Highest return": ("Return (%/yr)", False),
        "Lowest volatility": ("Volatility (%/yr)", True),
        "Smallest worst-crisis drawdown": ("Worst Crisis Drawdown (%)", False),
    }[goal]
    cand = cand.dropna(subset=[sort_col])

    if cand.empty:
        st.warning("No mix meets that crisis-loss cap in these years. Loosen the cap or widen the years.")
    else:
        best = cand.sort_values(sort_col, ascending=ascending).iloc[0]
        best_w = {s: best[s] for s in STRATS}
        st.success(f"**Suggested mix:** {label(best_w)}")
        compare = pd.DataFrame({"Suggested": best, "Your mix": you, "100% S&P 500": sp}).T[
            ["Return (%/yr)", "Volatility (%/yr)", "Sharpe", "Max Drawdown (%)", "Worst Crisis Drawdown (%)"]]
        st.dataframe(compare.style.format("{:.2f}", na_rep="n/a"), width="stretch")
        st.button("Use the suggested weights", on_click=set_weights, args=(best_w,), type="primary")

        fig2, ax = plt.subplots(figsize=(9, 5))
        sc = ax.scatter(G["Volatility (%/yr)"], G["Return (%/yr)"], c=G["Sharpe"], cmap="viridis", s=8, alpha=0.6)
        fig2.colorbar(sc, ax=ax, label="Sharpe")
        ax.scatter(you["Volatility (%/yr)"], you["Return (%/yr)"], marker="*", s=300, color="red",
                   edgecolor="white", label="Your mix", zorder=3)
        ax.scatter(sp["Volatility (%/yr)"], sp["Return (%/yr)"], marker="X", s=150, color="black",
                   label="100% S&P 500", zorder=3)
        ax.scatter(best["Volatility (%/yr)"], best["Return (%/yr)"], marker="D", s=110, color="orange",
                   edgecolor="black", label="Suggested", zorder=3)
        ax.set_xlabel("Volatility (%/yr)")
        ax.set_ylabel("Return (%/yr)")
        ax.set_title("Every possible mix: risk vs. return")
        ax.legend()
        st.pyplot(fig2)

    st.info("The optimizer picks the best mix with hindsight, on the same data it's judged on. "
            "A mix that was best in the past isn't guaranteed to be best in the next crash.")

    with st.expander("Compare all preset mixes"):
        P = pd.DataFrame({n: opt[STRATS] @ pd.Series(w).reindex(STRATS, fill_value=0) for n, w in PRESETS.items()})
        st.dataframe(summarize(P, opt.rf).style.format("{:.2f}", na_rep="n/a"), width="stretch")


with tab1:
    render_optimizer()

# =====================================================================
with tab2:
    chosen = st.multiselect("Strategies", STRATS, default=STRATS)
    show_mkt = st.checkbox("Show market (mktrf + rf)", value=True)
    if chosen:
        v = view.dropna(subset=chosen)
        growth = (1 + v[chosen]).cumprod()
        if show_mkt:
            growth["Market"] = (1 + v.mktrf + v.rf).cumprod()
        growth.index = growth.index.to_timestamp()
        fig, ax = plt.subplots(figsize=(11, 5))
        growth.plot(ax=ax, logy=log_scale)
        for a, b in CRASHES.values():
            ax.axvspan(pd.Timestamp(a), pd.Period(b, "M").to_timestamp(how="end"), color="grey", alpha=0.2)
        ax.set_ylabel("Growth of $1")
        ax.set_xlabel("")
        st.pyplot(fig)

        st.subheader(f"Performance, {y0}-{y1}")
        st.dataframe(summarize(v[chosen], v.rf).style.format("{:.2f}", na_rep="n/a"), width="stretch")

        st.subheader("Full-sample CAPM results")
        st.caption("Beta = sensitivity to the market. |Alpha t-stat| above 2 means the alpha is statistically significant.")
        st.dataframe(metrics.loc[[s for s in chosen if s in metrics.index]], width="stretch")

# =====================================================================
with tab3:
    st.subheader("Do stocks move together more in crashes?")
    st.caption("Average pairwise correlation between the stocks each strategy ever held.")
    st.dataframe(corr.style.format("{:.3f}"), width="stretch")

    crash_mask = pd.Series(False, index=port.index)
    for a, b in CRASHES.values():
        crash_mask |= (port.index >= pd.Period(a, "M")) & (port.index <= pd.Period(b, "M"))
    c1, c2 = st.columns(2)
    for col, title, rows in [(c1, "All months", port), (c2, "Crash months only", port[crash_mask])]:
        col.markdown(f"**Strategy return correlations: {title}**")
        col.dataframe(rows[STRATS].corr().style.format("{:.2f}")
                      .background_gradient(cmap="Blues", vmin=0, vmax=1), width="stretch")
