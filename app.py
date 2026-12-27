"""Vehicle-insurance cross-sell dashboard (Streamlit + Plotly) with a live prediction panel."""
from __future__ import annotations

import html
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

import predictor as P

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Cross-Sell Insights", page_icon="🔶", layout="wide", initial_sidebar_state="expanded")

NAV = ["Overview", "Customer Insights", "Channels & Regions", "Predict Purchase", "Planner"]
AGE_LABELS = ["25 & under", "26–35", "36–45", "46–55", "56–65", "66+"]
PREM_LABELS = ["At floor (2.6k)", "2.6–25k", "25–35k", "35–45k", "45–60k", "60k+"]
STOPS = ["#6B2208", "#C44D0A", "#FF4A1A", "#FF7A3D", "#FFB38A"]  # dark -> light (higher = brighter)
GREY = "#4A4A4A"  # (kept for reference; charts use T["grey"])
MIN_N = 100
VINT_LABELS = ["10-59", "60-109", "110-159", "160-209", "210-259", "260-299"]
VAGE_WORDS = {"< 1 Year": "cars under 1 year", "1-2 Year": "cars 1–2 years old", "> 2 Years": "cars older than 2 years"}

# ------------------------------------------------------------------ theme
# Dark is the default. Light mode is opt-in (toggle top-right) and remembered via ?theme=light + localStorage.
THEMES = {
    "dark": dict(
        axis="#8C8C8C", strong="#F5F5F5", tick="#CFCFCF", grid="rgba(255,255,255,.06)", axis_line="rgba(255,255,255,.08)",
        hov_bg="#151515", hov_fg="#F5F5F5", base_line="rgba(255,255,255,.35)", nline="rgba(255,179,138,.35)", nmark="rgba(255,179,138,.5)",
        grey="#4A4A4A", glow_op=0.16, ramp=STOPS,
        heat=[[0, "#1B1B1B"], [0.12, "#3a1708"], [0.5, "#C44D0A"], [1, "#FF4A1A"]], tile_on="#F5F5F5", tile_off="#8C8C8C",
        g_off="#262626", g_mark="#F5F5F5", g_lab="#8C8C8C", g_val="#F5F5F5", g_end="#6a6a6a",
        d_lit_hi="#FF7A3D", d_lit="#B2461B", d_off_hi="#8a8a8a", d_off="#3a3a3a", d_track="#1d1d1d", d_dot_stroke="#0B0B0C",
        d_thr="#F5F5F5", d_base="#FFB38A", d_scale="#555", leg_thr="#F5F5F5", leg_base="#FFB38A"),
    "light": dict(
        axis="#7A6455", strong="#2A1A12", tick="#4A372B", grid="rgba(120,50,15,.10)", axis_line="rgba(120,50,15,.18)",
        hov_bg="#FFF8F2", hov_fg="#2A1A12", base_line="rgba(90,40,10,.45)", nline="rgba(217,65,15,.40)", nmark="rgba(217,65,15,.60)",
        grey="#CDB8A8", glow_op=0.20, ramp=["#FFA878", "#FF8348", "#F2601F", "#D9410F", "#A82B05"],
        heat=[[0, "#F6E3D6"], [0.12, "#FFDCC6"], [0.5, "#FF9B6A"], [1, "#E8470F"]], tile_on="#2A1A12", tile_off="#7A6455",
        g_off="#EBD3C2", g_mark="#2A1A12", g_lab="#7A6455", g_val="#2A1A12", g_end="#7A6455",
        d_lit_hi="#D9410F", d_lit="#F08A5B", d_off_hi="#B79C89", d_off="#E0C8B8", d_track="#F2DCCD", d_dot_stroke="#FFEADB",
        d_thr="#2A1A12", d_base="#D9410F", d_scale="#7A6455", leg_thr="#2A1A12", leg_base="#C0350A"),
}
_qp = st.query_params.get("theme")
st.session_state.setdefault("theme_light", _qp == "light")
LIGHT = bool(st.session_state["theme_light"])
THEME = "light" if LIGHT else "dark"
T = THEMES[THEME]


def _theme_changed():
    if st.session_state.get("theme_light"):
        st.query_params["theme"] = "light"
    elif "theme" in st.query_params:
        del st.query_params["theme"]


_css = (HERE / "style.css").read_text()
if (HERE / "light.css").exists():
    _css += "\n" + (HERE / "light.css").read_text()  # always loaded; only active under html.xs-light (see THEME_JS) or the marker below
st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)  # identical on every run -> never re-parsed
# tiny hidden marker (separate element so the big stylesheet above never changes): "light is on" from the very first paint
st.markdown(f'<div class="xs-py-marker{" xs-py-light" if LIGHT else ""}" hidden></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading customers…")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(HERE / "train.csv").drop(columns=["id"])
    df["Age_Band"] = pd.cut(df["Age"], [0, 25, 35, 45, 55, 65, 200], labels=AGE_LABELS)
    df["Prem_Band"] = pd.cut(df["Annual_Premium"], [0, 2630, 25000, 35000, 45000, 60000, 1e12], labels=PREM_LABELS)
    df["Vintage_Band"] = pd.cut(df["Vintage"], [9, 59, 109, 159, 209, 259, 299], labels=VINT_LABELS)
    df["Gender"] = df["Gender"].astype("category")
    df["Vehicle_Damage"] = df["Vehicle_Damage"].astype("category")
    df["Vehicle_Age"] = pd.Categorical(df["Vehicle_Age"], categories=P.VEHICLE_AGES, ordered=True)
    return df


@st.cache_resource(show_spinner="Loading model…")
def get_bundle():
    return P.load_bundle()


def overall(df: pd.DataFrame) -> dict:
    """Unfiltered reference numbers (cached with the frame via session)."""
    return kpi_stats(df)


def kpi_stats(d: pd.DataFrame) -> dict:
    n = len(d)
    buyers = d[d["Response"] == 1]
    # "damaged & not yet insured" group: vehicle damaged and no insurance yet
    hot = d[(d["Vehicle_Damage"] == "Yes") & (d["Previously_Insured"] == 0)]
    va = d.groupby("Vehicle_Age", observed=True)["Response"].agg(["size", "mean"])
    va = va[va["size"] >= MIN_N]
    ch = d.groupby("Policy_Sales_Channel")["Response"].agg(["size", "mean"])
    ch = ch[ch["size"] >= 500]
    return dict(
        n=n, buyers=len(buyers), rate=(len(buyers) / n if n else np.nan),
        age=buyers["Age"].mean() if len(buyers) else np.nan,
        prem=buyers["Annual_Premium"].mean() if len(buyers) else np.nan,
        hot_rate=hot["Response"].mean() if len(hot) else np.nan, hot_n=len(hot),
        va_best=(va["mean"].idxmax() if len(va) else None), va_rate=(va["mean"].max() if len(va) else np.nan),
        ch_best=(ch["mean"].idxmax() if len(ch) else None), ch_rate=(ch["mean"].max() if len(ch) else np.nan),
        va_all=va["mean"].to_dict(), ch_all=ch["mean"].to_dict(),
    )


@st.cache_data(show_spinner=False)
def baseline() -> dict:
    return kpi_stats(load_data())


df_all = load_data()
BASE = baseline()
TOTAL = len(df_all)
BASE_NI = float((df_all["Previously_Insured"] == 0).mean())  # share not insured yet, all customers

# ------------------------------------------------------------------ session / filters
YES_NO = {1: "Yes", 0: "No"}
FILTER_DEFAULTS = dict(
    f_gender=["Female", "Male"], f_age=(20, 85), f_vage=P.VEHICLE_AGES, f_dmg=["Yes", "No"], f_prev=[0, 1],
    f_prem=(int(df_all["Annual_Premium"].min()), int(df_all["Annual_Premium"].max())), f_region=[], f_channel=[],
)
_pending = st.session_state.pop("_pending_filters", None)  # set by the chat assistant; must be applied before the filter widgets exist
if _pending:
    for _k, _v in _pending.items():
        st.session_state[_k] = _v
for _k, _v in FILTER_DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("nav", NAV[0])


def reset_filters():
    for k, v in FILTER_DEFAULTS.items():
        st.session_state[k] = v


def goto_predict():
    st.session_state["nav"] = "Predict Purchase"


# ------------------------------------------------------------------ svg icons
def svg(path: str, size=16, stroke="currentColor", fill="none", sw=1.8):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round">{path}</svg>')


I_TREND = svg('<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>')
I_ARROW = svg('<path d="M7 17L17 7"/><path d="M8 7h9v9"/>', 15, "#fff", sw=2.2)
I_USERS = svg('<circle cx="9" cy="8" r="3.2"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6"/><path d="M16 5.5a3 3 0 010 5.5M18 14.5c2 .7 3.5 2.6 3.5 5.5"/>')
I_FLAME = svg('<path d="M12 3c1 3.5 5 5.5 5 10a5 5 0 01-10 0c0-2 1-3.2 2-4 .2 1.5 1 2.3 2 2.5C10.5 8 11 5.5 12 3z"/>')
I_CAR = svg('<path d="M5 16l1.5-5A2 2 0 018.4 9.5h7.2A2 2 0 0117.5 11L19 16"/><rect x="3" y="16" width="18" height="3.5" rx="1.5"/><circle cx="7.5" cy="17.7" r=".6"/><circle cx="16.5" cy="17.7" r=".6"/>')
I_SIGNAL = svg('<path d="M4 18v-2M9 18v-6M14 18v-9M19 18V5"/>')
I_FILTER = svg('<path d="M4 5h16l-6 7.5V19l-4-2v-4.5z"/>', 14)
I_PEOPLE = svg('<circle cx="12" cy="8" r="3.5"/><path d="M5 20c0-3.9 3.1-7 7-7s7 3.1 7 7"/>', 14)
I_POLICY = svg('<path d="M12 3l7 3v5c0 5-3 8.5-7 10-4-1.5-7-5-7-10V6z"/>', 14)
I_LOGO = svg("<path d='M4 19l6-12 4 7 2-3 4 8z'/>", 15, "#fff", "#fff", 1.2)
I_GEM = svg('<path d="M6 4h12l4 6-10 11L2 10z"/><path d="M2 10h20M9 4l3 6 3-6M12 21L9 10M12 21l3-11"/>', 26, "#FF7A3D")


# ------------------------------------------------------------------ small html helpers
def esc(x) -> str:
    return html.escape(str(x))


def delta_pill(val: float, unit: str, digits=1, flat_eps=0.05, abs_text: str | None = None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return '<span class="pill flat">n/a</span>'
    cls = "up" if val > flat_eps else ("dn" if val < -flat_eps else "flat")
    arrow = "▲" if cls == "up" else ("▼" if cls == "dn" else "•")
    txt = abs_text if abs_text else f"{val:+.{digits}f} {unit}"
    return f'<span class="pill {cls}">{arrow} {txt}</span>'


def kpi_card(icon: str, value: str, caption: str, pill: str, small: str = "", tip: str = "", uid: str = "kf", back: str = "") -> str:
    """Big KPI card with a CSS-only flip: a hidden checkbox + the arrow <label>. Both faces share one grid cell."""
    sub = esc(small) if small else "&nbsp;"
    tt = f' title="{esc(tip)}"' if tip else ""
    name = caption  # already html-safe (e.g. "Damaged &amp; not yet insured")
    arrow = lambda: f'<label class="go" for="{uid}">{I_ARROW}</label>'  # noqa: E731
    front = (f'<div class="kpi kf-front"><div class="kpi-top"><span class="chip">{icon}</span>{arrow()}</div>'
             f'<div class="kpi-mid"><div class="kpi-val">{value}</div><div class="kpi-sub">{sub}</div></div>'
             f'<div class="kpi-bot"><span class="kpi-cap"{tt}>{caption}</span>{pill}</div></div>')
    back_face = (f'<div class="kpi kf-back"><div class="kpi-top"><span class="kb-title">{name}</span>{arrow()}</div>'
                 f'<div class="kb-body">{back}</div><div class="kb-badge">+x pp = difference from all customers</div></div>')
    return (f'<div class="kpi-wrap"><input type="checkbox" class="kf-cb" id="{uid}" role="button" aria-pressed="false" aria-label="Flip card: {esc(re.sub("<[^>]+>|&amp;", " ", name))}">'
            f'{front}{back_face}</div>')


def mini_item(label: str, value: str, delta_html: str) -> str:
    return f'<div class="m"><span class="l">{label}</span><b>{value}</b>{delta_html}</div>'


def mini_delta(val: float, text: str) -> str:
    cls = "up" if val > 0.0005 else ("dn" if val < -0.0005 else "flat")
    return f'<span class="d {cls}">{text}</span>'


def card_head(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="card-title">{esc(title)}</div>' + (f'<div class="card-sub">{esc(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def takeaway(text_html: str) -> None:
    st.markdown(f'<div class="takeaway">{text_html}</div>', unsafe_allow_html=True)


def pct(x: float, d=1) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{d}f}%"


def ramp(vals, floor=0.3):
    vals = np.asarray(vals, dtype=float)
    m = np.nanmax(vals) if len(vals) and np.nanmax(vals) > 0 else 1.0
    t = np.clip(floor + (1 - floor) * vals / m, 0, 1)
    return sample_colorscale(T["ramp"], list(t))


# ------------------------------------------------------------------ plotly helpers
def base_layout(fig: go.Figure, h=300, l=8, r=8, t=8, b=8) -> go.Figure:
    fig.update_layout(
        height=h, margin=dict(l=l, r=r, t=t, b=b), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11, color=T["axis"]), showlegend=False,
        hoverlabel=dict(bgcolor=T["hov_bg"], bordercolor="#FF4A1A", font=dict(family="Inter, sans-serif", size=12, color=T["hov_fg"])),
        bargap=0.38, barmode="overlay",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=T["axis_line"], tickfont=dict(size=11, color=T["axis"]))
    fig.update_yaxes(gridcolor=T["grid"], zeroline=False, tickfont=dict(size=11, color=T["axis"]))
    return fig


def agg_by(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.groupby(col, observed=True)["Response"].agg(n="size", buyers="sum")
    g["rate"] = g["buyers"] / g["n"]
    return g[g["n"] > 0]


HOVER = "<b>%{customdata[2]}</b><br>Customers: %{customdata[0]:,}<br>Buyers: %{customdata[1]:,}<br>Response rate: %{customdata[3]}<extra></extra>"


def _custom(g: pd.DataFrame, names):
    return np.column_stack([g["n"], g["buyers"], names, [f"{r * 100:.1f}%" for r in g["rate"]]])


def vbars(g: pd.DataFrame, base_rate: float, h=290, line_n=False) -> go.Figure:
    names = [str(i) for i in g.index]
    rate = g["rate"].to_numpy() * 100
    low = (g["n"] < MIN_N).to_numpy()
    cols = [T["grey"] if lw else c for lw, c in zip(low, ramp(rate))]
    text = [f"{r:.1f}%<br><span style='font-size:10px;color:{T['axis']}'>{n:,}</span>" + ("<br>⚠ few customers" if lw else "")
            for r, n, lw in zip(rate, g["n"], low)]
    if line_n:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
    else:
        fig = go.Figure()
    cd = _custom(g, names)
    glow = go.Bar(x=names, y=rate, marker=dict(color=cols, opacity=T["glow_op"], cornerradius=14), width=0.86, hoverinfo="skip")
    main = go.Bar(x=names, y=rate, width=0.56, marker=dict(color=cols, cornerradius=10, line=dict(width=0)), text=text, textposition="outside",
                  textfont=dict(color=T["strong"], size=12), customdata=cd, hovertemplate=HOVER, cliponaxis=False)
    if line_n:
        fig.add_trace(glow, secondary_y=False)
        fig.add_trace(main, secondary_y=False)
        fig.add_trace(go.Scatter(x=names, y=g["n"], mode="lines+markers", line=dict(color=T["nline"], width=2, dash="dot", shape="spline"),
                                 marker=dict(size=5, color=T["nmark"]), customdata=cd,
                                 hovertemplate="<b>%{customdata[2]}</b><br>Customers: %{y:,}<extra></extra>"), secondary_y=True)
        fig.update_yaxes(visible=False, secondary_y=True, range=[0, float(g["n"].max()) * 1.9])
    else:
        fig.add_trace(glow)
        fig.add_trace(main)
    base_layout(fig, h=h, t=36)
    fig.update_yaxes(range=[0, max(float(rate.max()) * 1.12, base_rate * 100 * 1.15)], ticksuffix="%", secondary_y=False if line_n else None)
    fig.add_hline(y=base_rate * 100, line=dict(color=T["base_line"], width=1, dash="dash"))
    return fig


def hbars(g: pd.DataFrame, prefix: str, base_rate: float, h=420) -> go.Figure:
    g = g.copy()
    names = [f"{prefix} {int(i)}" for i in g.index]
    rate = g["rate"].to_numpy() * 100
    low = (g["n"] < MIN_N).to_numpy()
    cols = [T["grey"] if lw else c for lw, c in zip(low, ramp(rate))]
    text = [f"{r:.1f}%  ·  {n:,} customers" + ("  ⚠" if lw else "") for r, n, lw in zip(rate, g["n"], low)]
    cd = _custom(g, names)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=rate, orientation="h", marker=dict(color=cols, opacity=T["glow_op"], cornerradius=14), width=0.84, hoverinfo="skip"))
    fig.add_trace(go.Bar(y=names, x=rate, orientation="h", width=0.52, marker=dict(color=cols, cornerradius=8), text=text, textposition="outside",
                         textfont=dict(color=T["strong"], size=11.5), customdata=cd, hovertemplate=HOVER, cliponaxis=False))
    base_layout(fig, h=h, l=4, r=10, t=6)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=12, color=T["tick"]))
    fig.update_xaxes(range=[0, max(float(rate.max()) * 1.75, 10)], ticksuffix="%", gridcolor=T["grid"], showgrid=True)
    fig.add_vline(x=base_rate * 100, line=dict(color=T["base_line"], width=1, dash="dash"))
    return fig


PLOT_CONFIG = {"scrollZoom": False, "doubleClick": False, "displayModeBar": False, "showTips": False, "staticPlot": False}


def show(fig: go.Figure, key: str):
    # no drag / zoom / pan, so swiping over a chart scrolls the page; hover and tap labels still work
    fig.update_layout(dragmode=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key)


# ------------------------------------------------------------------ SVG visuals
def gauge_svg(rate: float, base: float, caption: str = "not insured yet") -> str:
    N, cx, cy, r1, r2 = 30, 150, 150, 92, 126
    scale = 1.0  # fixed 0-100% scale
    filled = int(round(min(rate / scale, 1) * N))
    if rate > 0:
        filled = max(filled, 1)
    cols = sample_colorscale(STOPS[1:4], [i / (N - 1) for i in range(N)])
    seg = []
    for i in range(N):
        a = math.pi * (1 - i / (N - 1))
        x1, y1, x2, y2 = cx + r1 * math.cos(a), cy - r1 * math.sin(a), cx + r2 * math.cos(a), cy - r2 * math.sin(a)
        on = i < filled
        seg.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{cols[i] if on else T["g_off"]}" '
                   f'stroke-width="8" stroke-linecap="round"' + (' filter="url(#gl)"' if on else "") + "/>")
    ba = math.pi * (1 - min(base / scale, 1))
    bx1, by1, bx2, by2 = cx + 132 * math.cos(ba), cy - 132 * math.sin(ba), cx + 142 * math.cos(ba), cy - 142 * math.sin(ba)
    lx, ly = cx + 150 * math.cos(ba), cy - 150 * math.sin(ba)
    anchor = "end" if math.cos(ba) < -0.2 else ("start" if math.cos(ba) > 0.2 else "middle")
    return (f'<svg viewBox="-30 -6 360 200" xmlns="http://www.w3.org/2000/svg"><defs><filter id="gl" x="-50%" y="-50%" width="200%" height="200%">'
            f'<feGaussianBlur stdDeviation="2.6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>'
            + "".join(seg)
            + f'<line x1="{bx1:.1f}" y1="{by1:.1f}" x2="{bx2:.1f}" y2="{by2:.1f}" stroke="{T["g_mark"]}" stroke-width="2" stroke-linecap="round"/>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{T["g_lab"]}" font-size="10" text-anchor="{anchor}">avg {base * 100:.1f}%</text>'
            f'<text x="{cx}" y="{cy - 6}" fill="{T["g_val"]}" font-size="38" font-weight="300" text-anchor="middle">{rate * 100:.1f}%</text>'
            f'<text x="{cx}" y="{cy + 14}" fill="{T["g_lab"]}" font-size="11" text-anchor="middle">{caption}</text>'
            f'<text x="{cx - r2 + 4}" y="{cy + 30}" fill="{T["g_end"]}" font-size="10" text-anchor="middle">0%</text>'
            f'<text x="{cx + r2 - 4}" y="{cy + 30}" fill="{T["g_end"]}" font-size="10" text-anchor="middle">{int(scale * 100)}%</text></svg>')


def dial_svg(p: float) -> str:
    S, cx, cy = 1.0, 200, 200  # dial scale 0-100%
    frac = min(max(p / S, 0), 1)
    A0, SW = -135.0, 270.0

    def pt(frac_, r):
        th = math.radians(A0 + SW * frac_)
        return cx + r * math.sin(th), cy - r * math.cos(th)

    out = ['<svg viewBox="0 0 400 400" xmlns="http://www.w3.org/2000/svg"><defs>'
           '<filter id="dg" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="4" result="b"/>'
           '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'
           '<linearGradient id="pg" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#C44D0A"/><stop offset="1" stop-color="#FF7A3D"/></linearGradient>'
           '<radialGradient id="bgp" cx="50%" cy="50%" r="50%"><stop offset="60%" stop-color="rgba(255,74,26,0)"/><stop offset="100%" stop-color="rgba(255,74,26,.10)"/></radialGradient></defs>'
           f'<circle cx="{cx}" cy="{cy}" r="178" fill="url(#bgp)"/>']
    steps = 200  # 0.5% each
    for i in range(steps + 1):
        f = i / steps
        major, mid = i % 20 == 0, i % 10 == 0
        r_out, r_in = 172, (150 if major else 160 if mid else 165)
        x1, y1 = pt(f, r_in)
        x2, y2 = pt(f, r_out)
        lit = f <= frac + 1e-9
        col = T["d_lit_hi"] if lit and (major or mid) else (T["d_lit"] if lit else (T["d_off_hi"] if major else T["d_off"]))
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{2 if major else 1.2}" stroke-linecap="round"/>')
    for k in range(0, 11):
        f = k / 10
        x, y = pt(f, 136)
        out.append(f'<text x="{x:.1f}" y="{y + 3.5:.1f}" fill="{T["axis"]}" font-size="10.5" text-anchor="middle">{k * 10}%</text>')
    r = 118
    sx, sy = pt(0, r)
    ex, ey = pt(1, r)
    out.append(f'<path d="M{sx:.1f} {sy:.1f} A{r} {r} 0 1 1 {ex:.1f} {ey:.1f}" fill="none" stroke="{T["d_track"]}" stroke-width="10" stroke-linecap="round"/>')
    if frac > 0.002:
        px, py = pt(frac, r)
        large = 1 if SW * frac > 180 else 0
        out.append(f'<path d="M{sx:.1f} {sy:.1f} A{r} {r} 0 {large} 1 {px:.1f} {py:.1f}" fill="none" stroke="url(#pg)" stroke-width="10" stroke-linecap="round" filter="url(#dg)"/>')
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#FF4A1A" stroke="{T["d_dot_stroke"]}" stroke-width="2.5" filter="url(#dg)"/>')
    # threshold = solid white tick, baseline = dashed peach tick
    tx1, ty1 = pt(P.THRESHOLD / S, 96)
    tx2, ty2 = pt(P.THRESHOLD / S, 132)
    out.append(f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="{T["d_thr"]}" stroke-width="2.2" stroke-linecap="round"/>')
    bx1, by1 = pt(P.BASE_RATE / S, 104)
    bx2, by2 = pt(P.BASE_RATE / S, 124)
    out.append(f'<line x1="{bx1:.1f}" y1="{by1:.1f}" x2="{bx2:.1f}" y2="{by2:.1f}" stroke="{T["d_base"]}" stroke-width="1.6" stroke-dasharray="3 3"/>')
    out.append(f'<text x="{cx}" y="{cy + 6}" fill="{T["g_val"]}" font-size="68" font-weight="300" text-anchor="middle" letter-spacing="-2">{p * 100:.1f}<tspan font-size="30" fill="{T["axis"]}">%</tspan></text>')
    out.append(f'<text x="{cx}" y="{cy + 34}" fill="{T["axis"]}" font-size="13" text-anchor="middle">chance this customer buys</text>')
    out.append(f'<text x="{cx}" y="{cy + 132}" fill="{T["d_scale"]}" font-size="10.5" text-anchor="middle">dial scale 0–100%</text>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------ filters (sidebar)
GITHUB_URL = "https://github.com/nishaadmhatre-eng"
LINKEDIN_URL = "https://www.linkedin.com/in/nishaadmhatre"
I_GITHUB = ('<svg viewBox="0 0 24 24" width="17" height="17" fill="currentColor" aria-hidden="true"><path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.921.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12"/></svg>')
I_LINKEDIN = ('<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/></svg>')


def sidebar_filters() -> pd.DataFrame:
    with st.sidebar:
        st.markdown(
            '<div class="sb-social">'
            f'<a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer" aria-label="GitHub profile" title="GitHub">{I_GITHUB}</a>'
            f'<a href="{LINKEDIN_URL}" target="_blank" rel="noopener noreferrer" aria-label="LinkedIn profile" title="LinkedIn">{I_LINKEDIN}</a>'
            '</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="logo"><span class="mark">{I_LOGO}</span>'
            '<div>Cross-Sell Insights<small>Vehicle insurance</small></div></div>'
            '<div class="pill-top"><i></i>Why customers say yes</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sec"><span class="chip">{I_PEOPLE}</span>CUSTOMER FILTERS</div>', unsafe_allow_html=True)
        st.multiselect("Gender", ["Female", "Male"], key="f_gender")
        st.slider("Age range", 20, 85, key="f_age")
        st.markdown(f'<div class="sec"><span class="chip">{I_CAR}</span>VEHICLE FILTERS</div>', unsafe_allow_html=True)
        st.multiselect("Vehicle age", P.VEHICLE_AGES, key="f_vage")
        st.multiselect("Vehicle damage", ["Yes", "No"], key="f_dmg")
        st.markdown(f'<div class="sec"><span class="chip">{I_POLICY}</span>POLICY FILTERS</div>', unsafe_allow_html=True)
        st.multiselect("Previously insured", [0, 1], format_func=lambda v: YES_NO[v], key="f_prev")
        lo, hi = FILTER_DEFAULTS["f_prem"]
        st.slider("Annual premium", lo, hi, key="f_prem", format="%d")
        regions = sorted(df_all["Region_Code"].unique())
        channels = sorted(df_all["Policy_Sales_Channel"].unique())
        st.multiselect("Region (empty = all)", regions, format_func=lambda v: f"Region {int(v)}", key="f_region", placeholder="All regions")
        st.multiselect("Sales channel (empty = all)", channels, format_func=lambda v: f"Channel {int(v)}", key="f_channel", placeholder="All channels")

    s = st.session_state
    m = df_all["Gender"].isin(s.f_gender).to_numpy().copy()
    m &=df_all["Age"].between(*s.f_age).to_numpy()
    m &= df_all["Vehicle_Age"].isin(s.f_vage).to_numpy()
    m &= df_all["Vehicle_Damage"].isin(s.f_dmg).to_numpy()
    m &= df_all["Previously_Insured"].isin(s.f_prev).to_numpy()
    m &= df_all["Annual_Premium"].between(*s.f_prem).to_numpy()
    if s.f_region:
        m &= df_all["Region_Code"].isin(s.f_region).to_numpy()
    if s.f_channel:
        m &= df_all["Policy_Sales_Channel"].isin(s.f_channel).to_numpy()
    d = df_all[m]

    with st.sidebar:
        share = len(d) / TOTAL * 100
        share_txt = f"{share:.0f}%" if share >= 10 or share == 0 else f"{share:.1f}%"
        st.markdown(f'<div class="sel-count"><b>{len(d):,}</b> customers selected ({share_txt})</div>', unsafe_allow_html=True)
        if st.session_state["nav"] in ("Predict Purchase", "Planner"):
            st.markdown('<div class="foot">Filters apply to the analytics tabs, not to the predictor or planner.</div>'
                        '<style>[data-testid="stSidebar"] [data-testid="stSlider"],[data-testid="stSidebar"] [data-testid="stMultiSelect"]{opacity:.45}</style>', unsafe_allow_html=True)
        st.button("Reset filters", on_click=reset_filters, width="stretch", key="reset")
        with st.container(key="promo"):
            st.markdown(f'<div class="promo"><div class="gem">{I_GEM}</div><h4>Model card</h4>'
                        '<p>Calibrated XGBoost, ROC-AUC 0.855. Score any customer live.</p></div>', unsafe_allow_html=True)
            st.button("Open predictor", on_click=goto_predict, width="stretch", key="promo_btn")
    return d


# ------------------------------------------------------------------ tabs
def tab_overview(d: pd.DataFrame):
    k = kpi_stats(d)
    b = BASE
    pr = lambda cur, ref: (cur - ref) * 100  # noqa: E731  percentage points
    mini = (
        mini_item("Customers in view", f"{k['n']:,}", mini_delta(0, f"{k['n'] / TOTAL * 100:.0f}% of all"))
        + mini_item("Interested customers", f"{k['buyers']:,}", mini_delta(0, f"{k['buyers'] / b['buyers'] * 100:.0f}% of all"))
        + mini_item("Avg age of interested", f"{k['age']:.1f} yrs", mini_delta(k['age'] - b['age'], f"{k['age'] - b['age']:+.1f} yrs"))
        + mini_item("Avg premium of interested", f"{k['prem']:,.0f}", mini_delta(k['prem'] / b['prem'] - 1, f"{(k['prem'] / b['prem'] - 1) * 100:+.1f}%"))
    )
    st.markdown(f'<div class="minibar">{mini}</div>', unsafe_allow_html=True)

    cols = st.columns(4, gap="small")
    cards = [
        kpi_card(I_TREND, pct(k["rate"], 2), "Response rate", delta_pill(pr(k["rate"], b["rate"]), "pp"), uid="kf-rate",
                 back=f"Out of every 100 customers in view, about {k['rate'] * 100:.0f} said yes to buying vehicle insurance."),
        kpi_card(I_FLAME, pct(k["hot_rate"]), "Damaged &amp; not yet insured", delta_pill(pr(k["hot_rate"], b["hot_rate"]), "pp"), small=f"{k['hot_n']:,} customers", tip="Response rate among customers whose vehicle was damaged and who have no insurance yet.", uid="kf-hot",
                 back=(f"Customers whose vehicle was damaged and who have no insurance yet. {k['hot_rate'] * 100:.0f} out of every 100 of them said yes."
                       if k["hot_n"] else "Customers whose vehicle was damaged and who have no insurance yet. None are in the current selection.")),
    ]
    if k["va_best"] is not None:
        cards.append(kpi_card(I_CAR, pct(k["va_rate"]), "Best vehicle age", delta_pill(pr(k["va_rate"], b["va_all"].get(k["va_best"], k["va_rate"])), "pp"), small=k["va_best"], tip="Vehicle-age group with the highest response rate (100+ customers)", uid="kf-va",
                              back=f"The vehicle age group that says yes most often: {esc(k['va_best'])}, where {pct(k['va_rate'])} of customers said yes."))
    else:
        cards.append(kpi_card(I_CAR, "–", "Best vehicle age", delta_pill(float("nan"), ""), small="needs 100+ customers", uid="kf-va",
                              back="The vehicle age group that says yes most often. No group has 100+ customers in this selection yet."))
    if k["ch_best"] is not None:
        cards.append(kpi_card(I_SIGNAL, pct(k["ch_rate"]), "Best sales channel", delta_pill(pr(k["ch_rate"], b["ch_all"].get(k["ch_best"], k["ch_rate"])), "pp"),
                              small=f"Channel {int(k['ch_best'])}", tip="Among channels with 500+ customers", uid="kf-ch",
                              back=f"The sales channel with the highest yes rate (among channels with 500+ customers): channel {int(k['ch_best'])}, at {pct(k['ch_rate'])}."))
    else:
        cards.append(kpi_card(I_SIGNAL, "–", "Best sales channel", delta_pill(float("nan"), ""), small="needs 500+ customers", uid="kf-ch",
                              back="The sales channel with the highest yes rate. No channel has 500+ customers in this selection yet."))
    for c, h in zip(cols, cards):
        c.markdown(h, unsafe_allow_html=True)
    st.markdown('<div class="foot">Badges compare the selected customers with the full dataset. pp = percentage points.</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="small")
    with c1, st.container(key="card_loyalty"):
        card_head("Does customer loyalty matter?", f"Response rate by how long people have been customers (days). Dashed line = all customers ({BASE['rate'] * 100:.1f}%)")
        gv = agg_by(d, "Vintage_Band")
        show(vbars(gv, b["rate"], h=300), "vintage")
        gg = gv[gv["n"] >= MIN_N]
        if len(gg) >= 2:
            hi, lo = gg["rate"].idxmax(), gg["rate"].idxmin()
            rh, rl = gg.loc[hi, "rate"], gg.loc[lo, "rate"]
            if (rh - rl) * 100 <= 2:
                takeaway(f"Tenure barely matters: every band sits between <b>{rl * 100:.1f}%</b> and <b>{rh * 100:.1f}%</b>")
            elif rl > 0:
                takeaway(f"<b>{hi}</b> responds best at <b>{rh * 100:.1f}%</b>, <b>{rh / rl:.1f}x</b> the weakest band")
            else:
                takeaway(f"<b>{hi}</b> responds best at <b>{rh * 100:.1f}%</b>, while the weakest band has no buyers")
        else:
            takeaway("Only one tenure band (with 100+ customers) is in view.")
    with c2, st.container(key="card_gauge"):
        card_head("Untapped market", "Share of selected customers who don't have insurance yet")
        n_ni = int((d["Previously_Insured"] == 0).sum())
        share_ni = n_ni / len(d) if len(d) else 0.0
        st.markdown(f'<div class="gauge-wrap">{gauge_svg(share_ni, BASE_NI, "not insured yet")}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat3"><div><b>{n_ni:,}</b><span>not insured yet</span></div><div><b>{len(d) - n_ni:,}</b><span>already insured</span></div>'
                    f'<div><b>{BASE_NI * 100:.1f}%</b><span>all-customer average</span></div></div>', unsafe_allow_html=True)
        by = d[d["Response"] == 1]
        if len(by):
            takeaway(f"<b>{(by['Previously_Insured'] == 0).mean() * 100:.1f}%</b> of buyers in this selection were not insured yet")
        else:
            takeaway("No interested customers in this selection")

    c3, c4 = st.columns(2, gap="small")
    with c3, st.container(key="card_vage"):
        card_head("Older cars, more interest", f"Response rate by age of the vehicle. Dashed line = all customers ({BASE['rate'] * 100:.1f}%)")
        g = agg_by(d, "Vehicle_Age")
        show(vbars(g, b["rate"], h=300), "vage")
        gg = g[g["n"] >= MIN_N]
        if len(gg) >= 2:
            hi, lo = gg["rate"].idxmax(), gg["rate"].idxmin()
            ratio = gg.loc[hi, "rate"] / gg.loc[lo, "rate"] if gg.loc[lo, "rate"] > 0 else float("inf")
            tail = f"<b>{ratio:.1f}x</b> more than" if np.isfinite(ratio) else "while there are no buyers among"
            takeaway(f"{VAGE_WORDS[hi].capitalize()} respond {tail} {VAGE_WORDS[lo]}.")
        else:
            takeaway("Only one vehicle-age group (with 100+ customers) is in view.")
    with c4, st.container(key="card_tiles"):
        card_head("Insurance history × vehicle damage", "Response rate for each combination")
        fig, best = tiles(d)
        show(fig, "tiles")
        takeaway(best)


def tiles(d: pd.DataFrame):
    rows = [(0, "Not insured yet"), (1, "Already insured")]
    colsd = [("No", "No damage"), ("Yes", "Vehicle damaged")]
    z, cd, ann = [], [], []
    best = None
    for ri, (pi, pl) in enumerate(rows):
        zr, cr = [], []
        for ci, (dm, dl) in enumerate(colsd):
            s = d[(d["Previously_Insured"] == pi) & (d["Vehicle_Damage"] == dm)]["Response"]
            n, bu = len(s), int(s.sum())
            r = bu / n if n else np.nan
            zr.append(np.nan if n < MIN_N else r * 100)
            cr.append([n, bu, f"{pl} · {dl}", pct(r)])
            if n >= MIN_N and (best is None or r > best[0]):
                best = (r, n, pl, dl)
            txt = "⚠ few customers" if 0 < n < MIN_N else ("no customers" if n == 0 else f"<b style='font-size:24px;font-weight:300'>{r * 100:.1f}%</b><br><span style='font-size:11px'>{n:,} customers</span>")
            ann.append(dict(x=ci, y=ri, text=txt, showarrow=False, font=dict(color=T["tile_on"] if n >= MIN_N else T["tile_off"], size=12)))
        z.append(zr)
        cd.append(cr)
    zmax = np.nanmax(np.array(z, dtype=float)) if np.isfinite(np.array(z, dtype=float)).any() else 1
    fig = go.Figure(go.Heatmap(z=z, x=[c[1] for c in colsd], y=[r[1] for r in rows], customdata=cd, xgap=8, ygap=8, zmin=0, zmax=max(zmax, 1),
                               colorscale=T["heat"], showscale=False,
                               hovertemplate=HOVER.replace("%{customdata[2]}", "%{customdata[2]}")))
    base_layout(fig, h=300, l=4, r=4, t=4, b=4)
    fig.update_layout(annotations=ann)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=12, color=T["tick"]))
    fig.update_xaxes(side="top", showgrid=False, tickfont=dict(size=12, color=T["tick"]))
    if best:
        msg = f"Best combination: <b>{best[2].lower()} + {best[3].lower()}</b> at <b>{best[0] * 100:.1f}%</b> ({best[1]:,} customers)."
    else:
        msg = "Not enough customers in view to compare combinations."
    return fig, msg


def tab_insights(d: pd.DataFrame):
    b = BASE
    c1, c2 = st.columns(2, gap="small")
    with c1, st.container(key="card_age"):
        card_head("Response rate by age", f"Bars: response rate. Faint dotted line: number of customers. Dashed line = all customers ({BASE['rate'] * 100:.1f}%)")
        g = agg_by(d, "Age_Band")
        show(vbars(g, b["rate"], h=320, line_n=True), "age")
        gg = g[g["n"] >= MIN_N]
        if len(gg) >= 2:
            hi, lo = gg["rate"].idxmax(), gg["rate"].idxmin()
            ratio = gg.loc[hi, "rate"] / gg.loc[lo, "rate"] if gg.loc[lo, "rate"] > 0 else float("inf")
            takeaway(f"Ages <b>{hi}</b> respond best at <b>{gg.loc[hi, 'rate'] * 100:.1f}%</b>" + (f", {ratio:.1f}x the rate of ages {lo}." if np.isfinite(ratio) else f"; ages {lo} have no buyers."))
        else:
            takeaway("Only one age band (with 100+ customers) is in view.")
    with c2, st.container(key="card_gender"):
        card_head("Men vs women", f"Response rate by gender. Dashed line = all customers ({BASE['rate'] * 100:.1f}%)")
        g = agg_by(d, "Gender")
        show(vbars(g, b["rate"], h=320), "gender")
        if {"Male", "Female"} <= set(g.index) and g.loc["Female", "rate"] > 0:
            m_, f_ = g.loc["Male", "rate"], g.loc["Female", "rate"]
            takeaway(f"Men respond <b>{m_ * 100:.1f}%</b> vs women <b>{f_ * 100:.1f}%</b> ({m_ / f_:.2f}x).")
        else:
            takeaway("Both genders must be in view to compare them.")
    with st.container(key="card_prem"):
        card_head("Response rate by annual premium", f"Premium bands (k = thousand). Dashed line = all customers ({BASE['rate'] * 100:.1f}%)")
        g = agg_by(d, "Prem_Band")
        show(vbars(g, b["rate"], h=300), "prem")
        gg = g[g["n"] >= MIN_N]
        if len(gg) >= 2:
            spread = (gg["rate"].max() - gg["rate"].min()) * 100
            verdict = "premium is a weak signal next to damage or prior insurance" if spread < 10 else "premium matters more than usual in this view"
            takeaway(f"Rates range from <b>{gg['rate'].min() * 100:.1f}%</b> to <b>{gg['rate'].max() * 100:.1f}%</b> across bands ({spread:.1f} pp): {verdict}.")
        else:
            takeaway("Only one premium band (with 100+ customers) is in view.")


def tab_channels(d: pd.DataFrame):
    b = BASE
    c1, c2 = st.columns(2, gap="small")
    for col, key, prefix, ttl, sub in [
        (c1, "Policy_Sales_Channel", "Channel", "Top 10 sales channels", f"Biggest channels by customers; bar = response rate. Dashed line = all customers ({BASE['rate'] * 100:.1f}%)"),
        (c2, "Region_Code", "Region", "Top 10 regions", f"Biggest regions by customers; bar = response rate. Dashed line = all customers ({BASE['rate'] * 100:.1f}%)"),
    ]:
        with col, st.container(key=f"card_{prefix.lower()}"):
            card_head(ttl, sub)
            g = agg_by(d, key).sort_values("n", ascending=False).head(10)
            show(hbars(g, prefix, b["rate"]), prefix.lower())
            top, best = g.iloc[0], g["rate"].idxmax()
            if best == g.index[0]:
                takeaway(f"{prefix} <b>{int(best)}</b> is both the biggest and the best converter: <b>{top['rate'] * 100:.1f}%</b> of {int(top['n']):,} customers.")
            else:
                takeaway(f"{prefix} <b>{int(g.index[0])}</b> is the biggest ({int(top['n']):,} customers) but converts only <b>{top['rate'] * 100:.1f}%</b>; "
                         f"{prefix.lower()} <b>{int(best)}</b> does best here at <b>{g.loc[best, 'rate'] * 100:.1f}%</b>.")
    st.markdown('<div class="foot">Grey bars with ⚠ have fewer than 100 customers, so treat them with care.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ predictor
def defaults_from_data() -> dict:
    d = df_all
    return dict(
        p_gender=d["Gender"].mode()[0], p_age=int(d["Age"].median()), p_dl=int(d["Driving_License"].mode()[0]),
        p_region=float(d["Region_Code"].mode()[0]), p_prev=int(d["Previously_Insured"].mode()[0]),
        p_vage=str(d["Vehicle_Age"].mode()[0]), p_dmg=str(d["Vehicle_Damage"].mode()[0]),
        p_prem=int(round(d["Annual_Premium"].median())), p_channel=float(d["Policy_Sales_Channel"].mode()[0]),
    )


EXAMPLES = {
    "High intent": dict(p_gender="Male", p_age=44, p_dl=1, p_region=28.0, p_prev=0, p_vage="> 2 Years", p_dmg="Yes", p_prem=40454, p_channel=26.0),
    "Low intent": dict(p_gender="Male", p_age=21, p_dl=1, p_region=11.0, p_prev=1, p_vage="< 1 Year", p_dmg="No", p_prem=28619, p_channel=152.0),
}


def current_raw() -> dict:
    s = st.session_state
    return dict(Gender=s.p_gender, Age=s.p_age, Driving_License=s.p_dl, Region_Code=s.p_region, Previously_Insured=s.p_prev,
                Vehicle_Age=s.p_vage, Vehicle_Damage=s.p_dmg, Annual_Premium=s.p_prem, Policy_Sales_Channel=s.p_channel)


def run_prediction():
    raw = current_raw()
    p, X = P.predict_proba(raw, get_bundle())
    st.session_state["last"] = dict(raw=raw, p=p, X=X)


def apply_example():
    sel = st.session_state.get("ex_sel", "Average")
    vals = defaults_from_data() if sel == "Average" else EXAMPLES.get(sel)
    if vals:
        st.session_state.update(vals)
        run_prediction()


def tab_predict():
    for k, v in defaults_from_data().items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("ex_sel", "Average")
    if "last" not in st.session_state:
        run_prediction()

    left, right = st.columns([6, 5], gap="medium")
    with left, st.container(key="card_inputs"):
        card_head("Describe a customer", "Pick the values, then press Predict. Filters in the sidebar do not apply here.")
        st.selectbox("Example customer", ["Average", "High intent", "Low intent"], key="ex_sel", on_change=apply_example)
        regions = sorted(df_all["Region_Code"].unique())
        channels = sorted(df_all["Policy_Sales_Channel"].unique())
        yn = lambda v: "Yes (1)" if v == 1 else "No (0)"  # noqa: E731
        with st.form("predict_form", border=False):
            st.markdown('<div class="block-label">Customer</div>', unsafe_allow_html=True)
            a, b_ = st.columns(2)
            a.selectbox("Gender", ["Female", "Male"], key="p_gender")
            b_.number_input("Age", min_value=0, max_value=120, step=1, key="p_age", help="Training data covers ages 20 to 85")
            a, b_ = st.columns(2)
            a.selectbox("Driving licence", [1, 0], format_func=yn, key="p_dl")
            b_.selectbox("Region code", regions, format_func=lambda v: f"{int(v)}", key="p_region")
            st.markdown('<div class="block-label">Vehicle</div>', unsafe_allow_html=True)
            a, b_ = st.columns(2)
            a.selectbox("Vehicle age", P.VEHICLE_AGES, key="p_vage")
            b_.selectbox("Vehicle damage", ["Yes", "No"], key="p_dmg")
            st.number_input("Annual premium", min_value=0, max_value=5_000_000, step=500, key="p_prem", help="Training data covers 2,630 to 540,165")
            st.markdown('<div class="block-label">Policy</div>', unsafe_allow_html=True)
            a, b_ = st.columns(2)
            a.selectbox("Previously insured", [1, 0], format_func=yn, key="p_prev")
            b_.selectbox("Sales channel", channels, format_func=lambda v: f"{int(v)}", key="p_channel")
            submitted = st.form_submit_button("Predict probability", type="primary", width="stretch")
        if submitted:
            run_prediction()

    last = st.session_state["last"]
    p, raw = last["p"], last["raw"]
    v = P.verdict(p)
    chip = {"Low": ("low", "LOW", "Under 13%. Historically about 0 to 6% of customers in this band bought."),
            "Medium": ("med", "MEDIUM", "13 to 35%. Historically about 25% of customers in this band bought."),
            "High": ("high", "HIGH", "35% or more. Historically about 38% of customers in this band bought.")}[v]
    likely = p >= P.THRESHOLD
    warns = "".join(f"<div>⚠ {esc(w)}</div>" for w in P.range_warnings(raw))
    with right, st.container(key="card_result"):
        card_head("Purchase probability", "Calibrated XGBoost · ROC-AUC 0.855")
        st.markdown(
            f'<div class="res-wrap">{dial_svg(p)}'
            f'<div class="legend"><span><span style="color:{T["leg_thr"]}">▌</span> cut-off 12.97% (likely buyer above)</span>'
            f'<span><span style="color:{T["leg_base"]}">┆</span> average customer 12.26%</span></div>'
            f'<div style="margin-top:14px"><span class="verdict {chip[0]}">{chip[1]} · {"Likely buyer" if likely else "Unlikely buyer"}</span></div>'
            f'<div class="ctx"><b>{p / P.BASE_RATE:.1f}×</b> the average customer</div>'
            f'<div class="hist">{chip[2]}</div>'
            + (f'<div class="soft-warn">{warns}<div>The estimate is less reliable outside the training range.</div></div>' if warns else "")
            + "</div>", unsafe_allow_html=True)
        with st.expander("See model input"):
            rows = "".join(f"<tr><td>{esc(name)}</td><td>{val:g}</td></tr>" for name, val in last["X"].iloc[0].items())
            st.markdown(f'<table class="mi">{rows}</table>', unsafe_allow_html=True)
            st.caption("The 17 values sent to the model.")


# ------------------------------------------------------------------ page
d = sidebar_filters()

# Theme toggle (top-right). Visually replaced by a sun/moon pill in style.css; positioned absolutely so layout is untouched.
st.toggle("Light mode", key="theme_light", on_change=_theme_changed, label_visibility="collapsed", help=None)

t1, t2, t3 = st.columns([6, 2.1, 2], gap="small", vertical_alignment="center")
t1.markdown('<div class="topbar"><h1>Why customers buy vehicle insurance</h1><p>Every number is about the share of customers who said yes (Response = 1).</p></div>', unsafe_allow_html=True)
t2.download_button("Export filtered data (CSV)", data=lambda: d.drop(columns=["Age_Band", "Prem_Band", "Vintage_Band"]).to_csv(index=False), file_name="filtered_customers.csv",
                   mime="text/csv", width="stretch", key="export")
t3.button("＋ New prediction", on_click=goto_predict, width="stretch", key="newpred")

st.radio("Section", NAV, key="nav", horizontal=True, label_visibility="collapsed")
nav = st.session_state["nav"]

if nav == "Predict Purchase":
    tab_predict()
elif nav == "Planner":
    import planner
    planner.tab_planner()
elif len(d) == 0:
    st.markdown('<div class="empty"><div style="font-size:34px">🔍</div><h3>No customers match these filters</h3>'
                '<p>Widen the age or premium range, or press “Reset filters” in the sidebar.</p></div>', unsafe_allow_html=True)
elif nav == "Overview":
    with st.container(key="analytics"):
        tab_overview(d)
elif nav == "Customer Insights":
    with st.container(key="analytics"):
        tab_insights(d)
else:
    with st.container(key="analytics"):
        tab_channels(d)

# ---- touch helper (runs once in the parent page): a second tap on the same bar hides its label;
#      tapping elsewhere or scrolling hides it too. Touch events only, so desktop hover is untouched.
import streamlit.components.v1 as components  # noqa: E402

TAP_JS = r"""
(function () {
  var p = window.parent;
  if (!p || p.__tapHideLoaded) return;
  p.__tapHideLoaded = true;
  var code = '(' + function () {
    var doc = document, st = null;
    function key(gd) {
      var h = gd && gd._hoverdata;
      if (!h || !h.length) return '';
      return h.map(function (q) { return q.curveNumber + ':' + (q.pointNumber != null ? q.pointNumber : q.pointIndex); }).join('|');
    }
    function unhover(gd) {
      var layer = gd.querySelector('.nsewdrag') || gd.querySelector('.draglayer .drag') || gd.querySelector('.main-svg');
      if (!layer) return;
      layer.dispatchEvent(new MouseEvent('mouseout', { bubbles: true, cancelable: true, view: window, relatedTarget: doc.body }));
    }
    function hideAll(except) {
      doc.querySelectorAll('.js-plotly-plot').forEach(function (gd) { if (gd !== except && key(gd)) unhover(gd); });
    }
    doc.addEventListener('touchstart', function (e) {
      var t = e.touches[0], gd = e.target.closest ? e.target.closest('.js-plotly-plot') : null;
      st = { x: t.clientX, y: t.clientY, moved: false, gd: gd, before: gd ? key(gd) : '' };
      hideAll(gd);
      if (gd) e.stopPropagation();   // keep Plotly's own touch handler from blocking page scroll
    }, { capture: true, passive: true });
    doc.addEventListener('touchmove', function (e) {
      if (!st) return;
      var t = e.touches[0];
      if (!st.moved && (Math.abs(t.clientX - st.x) > 8 || Math.abs(t.clientY - st.y) > 8)) { st.moved = true; hideAll(null); }
      if (st.gd) e.stopPropagation();
    }, { capture: true, passive: true });
    doc.addEventListener('touchend', function (e) {
      var s = st; st = null;
      if (s && s.gd) e.stopPropagation();
      if (!s || s.moved || !s.gd || !s.before) return;
      setTimeout(function () { if (key(s.gd) === s.before) unhover(s.gd); }, 120);   // same bar tapped again -> hide
    }, { capture: true, passive: true });
    doc.addEventListener('scroll', function () { hideAll(null); }, { capture: true, passive: true });
    // keyboard + screen-reader state for the KPI flip cards (the flip itself is CSS only)
    doc.addEventListener('change', function (e) {
      if (e.target && e.target.classList && e.target.classList.contains('kf-cb')) e.target.setAttribute('aria-pressed', e.target.checked ? 'true' : 'false');
    }, true);
    doc.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' && e.target && e.target.classList && e.target.classList.contains('kf-cb')) { e.preventDefault(); e.target.click(); }
    }, true);
  } + ')();';
  var s = p.document.createElement('script');
  s.text = code;
  p.document.head.appendChild(s);
})();
"""
components.html(f"<script>{TAP_JS}</script>", height=0)

import chatbot  # noqa: E402  (floating "Ask the data" assistant)
chatbot.chat_widget(d, TOTAL, BASE["rate"], FILTER_DEFAULTS, dict(base_rate=P.BASE_RATE, threshold=P.THRESHOLD),
                    chatbot.get_opts(df_all, FILTER_DEFAULTS, P.VEHICLE_AGES))

# ---- remember the theme: store it in localStorage and, on a brand-new visit with no ?theme param, restore a saved light choice once.
#      The code is injected into the parent page (like TAP_JS) because the component iframe is not allowed to navigate its parent.
THEME_JS = r"""
(function () {
  var p = window.parent, mode = "__MODE__";
  var code = '(' + function (mode) {
    try {
      var root = document.documentElement;
      if (!window.__xsFade) {
        window.__xsFade = true;
        document.addEventListener('click', function (e) {
          var l = e.target && e.target.closest && e.target.closest('.st-key-theme_light label');
          if (!l) return;
          // switch the colours right now; the server re-run confirms it a moment later
          setTimeout(function () {
            var inp = document.querySelector('.st-key-theme_light input');
            if (!inp) return;
            var on = inp.checked;
            var swap = function () {
              root.classList.toggle('xs-light', on);
              root.classList.toggle('xs-dark', !on);
              // charts/dials are drawn by the server, so hide them until the fresh (re-coloured) ones arrive
              root.classList.add('xs-fading');
              setTimeout(function () { root.classList.remove('xs-fading'); }, 6000);
            };
            var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            if (document.startViewTransition && !calm) { document.startViewTransition(swap); } else { swap(); }
          }, 40);
        }, true);
      }
      root.classList.remove('xs-fading', 'xs-dark');
      root.classList.toggle('xs-light', mode === 'light');
      var ls = window.localStorage, ss = window.sessionStorage;
      var first = !ss.getItem('xs_theme_checked');
      ss.setItem('xs_theme_checked', '1');
      var url = new URL(window.location.href);
      var hasParam = url.searchParams.get('theme') === 'light';
      if (first && !hasParam && mode === 'dark' && ls.getItem('xs_theme') === 'light') {
        url.searchParams.set('theme', 'light');
        window.location.replace(url.toString());
        return;
      }
      ls.setItem('xs_theme', mode);
    } catch (e) {}
  } + ')(' + JSON.stringify(mode) + ');';
  var s = p.document.createElement('script');
  s.text = code;
  p.document.head.appendChild(s);
})();
"""
components.html(f"<script>{THEME_JS.replace('__MODE__', THEME)}\n{chatbot.CHAT_JS}</script>", height=0)
