"""
Streamlit dashboard for the fuzzy trading decision engine.

Run from the project root:   streamlit run app.py

It imports the existing project code (fuzzy_score, apply_rules, run_backtest ...),
so nothing in the engine itself is changed or duplicated.
"""

import json
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from backtester import Portfolio, run_backtest          # noqa: E402
from baselines import rsi_rule_decide, run_buy_and_hold  # noqa: E402
from config import START_CASH                            # noqa: E402
from decide import make_decide                           # noqa: E402
from fuzzy_engine import (DEFAULT_PARAMS, fuzzy_score,   # noqa: E402
                          _shoulder_low, _shoulder_high, _triangle)
from metrics import compute_metrics                      # noqa: E402
from rules import apply_rules                            # noqa: E402

st.set_page_config(page_title="Fuzzy Trading Decision Engine", page_icon="📈", layout="wide")

GREEN, RED, GREY, BLUE = "#2e9e5b", "#d64545", "#8a8f98", "#3b6fd4"
ACTION_COLOR = {"BUY": GREEN, "SELL": RED, "HOLD": GREY}

RULE_TEXT = [
    "RSI low & crossover positive → strong buy",
    "RSI low & crossover near zero → buy",
    "RSI low & crossover negative → hold",
    "RSI medium & crossover positive → buy",
    "RSI medium & crossover near zero → hold",
    "RSI medium & crossover negative → sell",
    "RSI high & crossover negative → strong sell",
    "RSI high & crossover near zero → sell",
    "RSI high & crossover positive → hold",
    "Exposure low → lean buy",
    "Exposure high → lean sell",
]


# --------------------------------------------------------------------------- data
@st.cache_data
def load_data(name):
    df = pd.read_csv(ROOT / "data" / "processed" / name, parse_dates=["Date"])
    df["Crossover_pct"] = df["Crossover"] / df["MA_long"] * 100   # same as run_experiments.load
    return df


@st.cache_data
def load_tuned():
    path = ROOT / "results" / "best_params.json"
    if path.exists():
        return {**DEFAULT_PARAMS, **json.loads(path.read_text())}
    return None


@st.cache_data
def load_table(name):
    path = ROOT / "results" / "tables" / name
    return pd.read_csv(path, index_col=0) if path.exists() else None


@st.cache_data
def cached_baselines(dataset):
    df = load_data(dataset)
    return {"Buy and hold": run_buy_and_hold(df)[0],
            "RSI rule": run_backtest(df, rsi_rule_decide)[0]}


@st.cache_data
def cached_fuzzy_run(dataset, params_key):
    """Backtest the fuzzy system and also record what it 'saw' on each day."""
    df = load_data(dataset)
    p = dict(params_key)
    decide_fn = make_decide(p)
    extras = []

    def traced(day, pf):
        exposure = pf.exposure(day.Close)
        score = fuzzy_score(day.RSI, day.Crossover_pct, exposure, p)
        action = decide_fn(day, pf)
        extras.append((exposure, score, action))
        return action

    log, pnls = run_backtest(df, traced)
    log[["Exposure", "Score", "Decision"]] = pd.DataFrame(extras, index=log.index)
    return log, pnls


@st.cache_data
def cached_rsi_run(dataset):
    df = load_data(dataset)
    extras = []

    def traced(day, pf):
        a = rsi_rule_decide(day, pf)
        extras.append((pf.exposure(day.Close), float("nan"), a))
        return a

    log, pnls = run_backtest(df, traced)
    log[["Exposure", "Score", "Decision"]] = pd.DataFrame(extras, index=log.index)
    return log, pnls


# ---------------------------------------------------------------- fuzzy internals
def explain(rsi, cross, exposure, p):
    """Membership degrees and the 11 rule strengths (mirrors fuzzy_score)."""
    mem = {
        "RSI": {"low": _shoulder_low(rsi, p["rsi_lo"], 50.0),
                "medium": _triangle(rsi, p["rsi_lo"], 50.0, p["rsi_hi"]),
                "high": _shoulder_high(rsi, 50.0, p["rsi_hi"])},
        "Crossover": {"negative": _shoulder_low(cross, -p["cross_scale"], 0.0),
                      "near zero": _triangle(cross, -p["cross_scale"], 0.0, p["cross_scale"]),
                      "positive": _shoulder_high(cross, 0.0, p["cross_scale"])},
        "Exposure": {"low": _shoulder_low(exposure, p["exp_lo"], 0.5),
                     "high": _shoulder_high(exposure, 0.5, p["exp_hi"])},
    }
    r, c, e = mem["RSI"], mem["Crossover"], mem["Exposure"]
    strengths = [min(r["low"], c["positive"]), min(r["low"], c["near zero"]),
                 min(r["low"], c["negative"]), min(r["medium"], c["positive"]),
                 min(r["medium"], c["near zero"]), min(r["medium"], c["negative"]),
                 min(r["high"], c["negative"]), min(r["high"], c["near zero"]),
                 min(r["high"], c["positive"]), e["low"], e["high"]]
    outputs = [1.0, 0.5, 0.0, 0.5, 0.0, -0.5, -1.0, -0.5, 0.0, 0.5, -0.5]
    return mem, strengths, outputs


def portfolio_from_exposure(exposure, price=100.0, total=float(START_CASH)):
    """Build a Portfolio whose exposure matches the slider, so the real rule layer can run."""
    pf = Portfolio(cash=total * (1 - exposure))
    pf.shares = total * exposure / price
    return pf, price


def badge(action, label=None):
    color = ACTION_COLOR[action]
    return (f"<div style='background:{color}; color:white; padding:14px 0; border-radius:10px; "
            f"text-align:center; font-size:30px; font-weight:700;'>{label or action}</div>")


def veto_reason(proposed, final, pf, price, p):
    if proposed == final:
        return "Rule layer approved the proposed action."
    if proposed == "BUY" and pf.cash <= 0:
        return "Rule 1: no cash left, so a BUY is impossible."
    if proposed == "BUY":
        return f"Rule 2: this buy would push exposure above the {p['max_exposure']:.0%} limit."
    return "Rule 3: no shares held, so a SELL is impossible."


# ---------------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
tuned = load_tuned()
presets = ["Tuned (annealing)", "Untuned (defaults)", "Custom"] if tuned else ["Untuned (defaults)", "Custom"]
preset = st.sidebar.radio("Fuzzy engine settings", presets)

if preset.startswith("Tuned"):
    params = dict(tuned)
elif preset.startswith("Untuned"):
    params = dict(DEFAULT_PARAMS)
else:
    base = tuned or DEFAULT_PARAMS
    params = {
        "rsi_lo": st.sidebar.slider("rsi_lo", 10.0, 49.0, float(base["rsi_lo"])),
        "rsi_hi": st.sidebar.slider("rsi_hi", 51.0, 95.0, float(base["rsi_hi"])),
        "cross_scale": st.sidebar.slider("cross_scale (%)", 0.5, 10.0, float(base["cross_scale"])),
        "exp_lo": st.sidebar.slider("exp_lo", 0.05, 0.49, float(base["exp_lo"])),
        "exp_hi": st.sidebar.slider("exp_hi", 0.51, 0.95, float(base["exp_hi"])),
        "buy_cut": st.sidebar.slider("buy_cut", 0.05, 0.95, float(base["buy_cut"])),
        "sell_cut": st.sidebar.slider("sell_cut", -0.95, -0.05, float(base["sell_cut"])),
        "max_exposure": st.sidebar.slider("max_exposure", 0.30, 1.00, float(base["max_exposure"])),
    }

with st.sidebar.expander("Current settings", expanded=False):
    st.dataframe(pd.DataFrame({"value": {k: round(v, 3) for k, v in params.items()}}))

st.title("📈 Fuzzy Trading Decision Engine")
st.caption("RSI + moving-average crossover + portfolio exposure → fuzzy score → rule layer → BUY / HOLD / SELL. "
           "Backtested on KSE-100 data.")

tab_lab, tab_replay, tab_results = st.tabs(["🎛️ Decision lab", "▶️ Replay", "📊 Results"])

# ------------------------------------------------------------------ Decision lab
with tab_lab:
    st.subheader("Try your own inputs")
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        rsi = st.slider("RSI", 0.0, 100.0, 35.0, 0.5, help="Below ~30 = oversold, above ~70 = overbought")
        cross = st.slider("MA crossover (% of long average)", -10.0, 10.0, 1.0, 0.1,
                          help="Short MA minus long MA, as a percent of the long MA")
        exposure = st.slider("Portfolio exposure (share of value in the index)", 0.0, 1.0, 0.40, 0.01)

    score = fuzzy_score(rsi, cross, exposure, params)
    proposed = "BUY" if score >= params["buy_cut"] else "SELL" if score <= params["sell_cut"] else "HOLD"
    pf, price = portfolio_from_exposure(exposure)
    final = apply_rules(proposed, pf, price, params)

    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Fuzzy score", f"{score:+.3f}")
        c2.markdown("**Fuzzy engine proposes**" + badge(proposed), unsafe_allow_html=True)
        c3.markdown("**Final (after rules)**" + badge(final), unsafe_allow_html=True)
        st.caption(f"Thresholds: BUY if score ≥ {params['buy_cut']:+.2f}, SELL if score ≤ {params['sell_cut']:+.2f}.")
        if proposed != final:
            st.warning("🛡️ **Vetoed.** " + veto_reason(proposed, final, pf, price, params))
        else:
            st.success("✅ " + veto_reason(proposed, final, pf, price, params))

        zones = pd.DataFrame({
            "start": [-1, params["sell_cut"], params["buy_cut"]],
            "end": [params["sell_cut"], params["buy_cut"], 1],
            "zone": ["SELL", "HOLD", "BUY"]})
        bar = alt.Chart(zones).mark_rect(opacity=0.35, height=26).encode(
            x=alt.X("start:Q", scale=alt.Scale(domain=[-1, 1]), title="score"), x2="end:Q",
            color=alt.Color("zone:N", scale=alt.Scale(domain=list(ACTION_COLOR), range=list(ACTION_COLOR.values())),
                            legend=None))
        marker = alt.Chart(pd.DataFrame({"s": [score]})).mark_rule(color="black", size=4).encode(x="s:Q")
        st.altair_chart((bar + marker).properties(height=60), width="stretch")

    st.divider()
    st.subheader("How the score was built")
    mem, strengths, outputs = explain(rsi, cross, exposure, params)

    m_cols = st.columns(3)
    for col, (name, labels) in zip(m_cols, mem.items()):
        with col:
            st.markdown(f"**{name} membership**")
            d = pd.DataFrame({"label": list(labels), "degree": list(labels.values())})
            ch = alt.Chart(d).mark_bar(color=BLUE).encode(
                x=alt.X("degree:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("label:N", sort=None, title=None)).properties(height=36 * len(d) + 20)
            st.altair_chart(ch, width="stretch")

    rules_df = pd.DataFrame({
        "Rule": [f"{i + 1}. {t}" for i, t in enumerate(RULE_TEXT)],
        "Strength": strengths,
        "Output": outputs,
    })
    rules_df["Contribution"] = rules_df["Strength"] * rules_df["Output"]
    total = sum(strengths)

    rc1, rc2 = st.columns([1.4, 1])
    with rc1:
        st.markdown("**Rule strengths** (AND = the smaller of the two memberships)")
        ch = alt.Chart(rules_df).mark_bar().encode(
            x=alt.X("Strength:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Rule:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Output:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[RED, GREY, GREEN]), legend=None),
            tooltip=["Rule", alt.Tooltip("Strength:Q", format=".3f"), "Output"]).properties(height=330)
        st.altair_chart(ch, width="stretch")
        st.caption("Bar colour = what the rule votes for (green buy, grey hold, red sell).")
    with rc2:
        st.markdown("**Defuzzification**")
        st.write(f"Score = Σ(strength × output) / Σ(strength) = "
                 f"{sum(rules_df['Contribution']):+.3f} / {total:.3f} = **{score:+.3f}**"
                 if total > 0 else "No rule fired, so the score is 0.")
        show = rules_df.copy()
        show["Strength"] = show["Strength"].round(3)
        show["Contribution"] = show["Contribution"].round(3)
        show.insert(0, "#", range(1, len(show) + 1))
        st.dataframe(show[show["Strength"] > 0].drop(columns="Rule"), hide_index=True, width="stretch")

# ------------------------------------------------------------------------ Replay
with tab_replay:
    st.subheader("Replay the backtest day by day")
    rc = st.columns([1, 1, 1])
    dataset_label = rc[0].selectbox("Period", ["Test (2020 – Aug 2024)", "Train (2004 – 2019)"])
    dataset = "test.csv" if dataset_label.startswith("Test") else "train.csv"
    system = rc[1].selectbox("System", [f"Fuzzy + rules ({preset})", "RSI rule"])
    speed = rc[2].select_slider("Playback speed (days per frame)", [1, 2, 5, 10, 20, 50], value=10)

    df = load_data(dataset)
    if system.startswith("Fuzzy"):
        log, _ = cached_fuzzy_run(dataset, tuple(sorted(params.items())))
    else:
        log, _ = cached_rsi_run(dataset)
    bh = cached_baselines(dataset)["Buy and hold"]
    n = len(log)

    # Apply any pending jump (set by Reset / end of Play) before the slider is created
    if "pending_day" in st.session_state:
        st.session_state.day_slider = min(st.session_state.pop("pending_day"), n - 1)
    st.session_state.setdefault("day_slider", min(100, n - 1))
    st.session_state.day_slider = min(st.session_state.day_slider, n - 1)

    b1, b2, _ = st.columns([1, 1, 6])
    play = b1.button("▶ Play", width="stretch")
    if b2.button("⏮ Reset", width="stretch"):
        st.session_state.pending_day = 0
        st.rerun()

    st.slider("Day", 0, n - 1, key="day_slider")

    view = st.empty()

    def draw(i):
        upto = log.iloc[: i + 1]
        row = log.iloc[i]
        x_scale = alt.Scale(domain=[log["Date"].min(), log["Date"].max()])
        price_line = alt.Chart(upto).mark_line(color="#555").encode(
            x=alt.X("Date:T", scale=x_scale, title=None),
            y=alt.Y("Close:Q", scale=alt.Scale(domain=[log["Close"].min() * 0.95, log["Close"].max() * 1.05]),
                    title="KSE-100 close"))
        trades = upto[upto["Action"] != "HOLD"]
        pts = alt.Chart(trades).mark_point(filled=True, size=70, opacity=0.9).encode(
            x="Date:T", y="Close:Q",
            color=alt.Color("Action:N", scale=alt.Scale(domain=["BUY", "SELL"], range=[GREEN, RED]),
                            legend=alt.Legend(orient="top")),
            shape=alt.Shape("Action:N", scale=alt.Scale(domain=["BUY", "SELL"],
                                                        range=["triangle-up", "triangle-down"])),
            tooltip=["Date:T", "Action", "Close"])
        price_chart = (price_line + pts).properties(height=260)

        eq = pd.concat([upto[["Date", "Value"]].assign(System="This system"),
                        bh.iloc[: i + 1][["Date", "Value"]].assign(System="Buy and hold")])
        all_vals = pd.concat([log["Value"], bh["Value"]])
        eq_chart = alt.Chart(eq).mark_line().encode(
            x=alt.X("Date:T", scale=x_scale, title=None),
            y=alt.Y("Value:Q", scale=alt.Scale(domain=[all_vals.min() * 0.95, all_vals.max() * 1.05]),
                    title="Portfolio value (Rs.)"),
            color=alt.Color("System:N", scale=alt.Scale(domain=["This system", "Buy and hold"],
                                                         range=[BLUE, "#bbb"]),
                            legend=alt.Legend(orient="top"))).properties(height=220)

        with view.container():
            k = st.columns(6)
            k[0].metric("Date", row["Date"].strftime("%Y-%m-%d"))
            k[1].metric("Close", f"{row['Close']:,.0f}")
            k[2].metric("Portfolio", f"Rs. {row['Value']:,.0f}",
                        f"{(row['Value'] / START_CASH - 1) * 100:+.1f}%")
            k[3].metric("Exposure", f"{row['Exposure']:.0%}")
            k[4].metric("Executed today", row["Action"])
            k[5].metric("Decision for tomorrow", row["Decision"])
            if system.startswith("Fuzzy"):
                d = df.iloc[i]
                st.caption(f"Inputs today: RSI {d['RSI']:.1f}, crossover {d['Crossover_pct']:+.2f}%, "
                           f"exposure {row['Exposure']:.0%} → fuzzy score {row['Score']:+.3f}")
            st.altair_chart(price_chart, width="stretch")
            st.altair_chart(eq_chart, width="stretch")

    if play:
        for i in range(st.session_state.day_slider, n, speed):
            draw(i)
            time.sleep(0.15)
        draw(n - 1)
        st.session_state.pending_day = n - 1
    else:
        draw(st.session_state.day_slider)

    st.caption("Decisions are made at the close and executed at the next day's close, "
               "so nothing uses information from the day it trades on.")

# ----------------------------------------------------------------------- Results
with tab_results:
    st.subheader("Comparison of the four systems")
    which = st.radio("Period", ["Test (2020 – Aug 2024)", "Train (2004 – 2019)"], horizontal=True)
    tbl = load_table("results_test.csv" if which.startswith("Test") else "results_train.csv")

    if tbl is None:
        st.info("No saved results yet. Run `python src/run_experiments.py` first.")
    else:
        pretty = tbl.rename(columns={"total_return_%": "Return %", "sharpe": "Sharpe",
                                     "max_drawdown_%": "Max drawdown %", "win_rate_%": "Win rate %",
                                     "n_trades": "Trades"})
        st.dataframe(pretty, width="stretch")

        if which.startswith("Test") and "Fuzzy + rules + annealing (tuned)" in tbl.index:
            t, b = tbl.loc["Fuzzy + rules + annealing (tuned)"], tbl.loc["Buy and hold"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Tuned max drawdown", f"{t['max_drawdown_%']:.1f}%",
                      f"{t['max_drawdown_%'] - b['max_drawdown_%']:+.1f} pts vs buy-and-hold (shallower)",
                      delta_color="normal")
            c2.metric("Tuned return", f"{t['total_return_%']:.1f}%",
                      f"{t['total_return_%'] - b['total_return_%']:+.1f} pts vs buy-and-hold",
                      delta_color="normal")
            c3.metric("Tuned Sharpe", f"{t['sharpe']:.3f}", f"{t['sharpe'] - b['sharpe']:+.3f} vs buy-and-hold",
                      delta_color="normal")
            st.caption("Honest read: the tuned system is a risk-managed engine, not a return-maximiser. "
                       "It cuts the drawdown but gives up return versus buy-and-hold.")

    st.subheader("Equity curves")
    ds = "test.csv" if which.startswith("Test") else "train.csv"
    curves = {k: v for k, v in cached_baselines(ds).items()}
    curves["Fuzzy + rules (untuned)"] = cached_fuzzy_run(ds, tuple(sorted(DEFAULT_PARAMS.items())))[0]
    if tuned:
        curves["Fuzzy + rules + annealing (tuned)"] = cached_fuzzy_run(ds, tuple(sorted(tuned.items())))[0]
    eq_all = pd.concat([v[["Date", "Value"]].assign(System=k) for k, v in curves.items()])
    st.altair_chart(
        alt.Chart(eq_all).mark_line().encode(
            x=alt.X("Date:T", title=None), y=alt.Y("Value:Q", title="Portfolio value (Rs.)"),
            color=alt.Color("System:N", legend=alt.Legend(orient="top")),
            tooltip=["System", "Date:T", alt.Tooltip("Value:Q", format=",.0f")]).properties(height=380).interactive(),
        width="stretch")

    plot = ROOT / "results" / "plots" / "annealing_progress.png"
    if plot.exists():
        st.subheader("Simulated annealing progress")
        st.image(str(plot), width=700)
        if tuned:
            st.markdown("**Tuned settings found (train data only)**")
            st.dataframe(pd.DataFrame({"tuned": {k: round(v, 3) for k, v in tuned.items()},
                                       "default": {k: v for k, v in DEFAULT_PARAMS.items()}}),
                         width="stretch")
