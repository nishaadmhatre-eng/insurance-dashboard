"""Planner tab: ask the campaign-planner agent a question; shows its answer, a verification badge and every step it took."""
from __future__ import annotations
import html, json, os, time
from datetime import date
import streamlit as st

SESSION_CAP = 5      # questions per browser session
DAILY_CAP = 80       # questions per day for the whole app (each uses ~2-3 model requests; protects the free Gemini quota)

EXAMPLES = [
    "I have 5,000 calls. Which strategy should I use?",
    "Which age band should we focus on?",
    "Restricted to males, with 20,000 calls, which call strategy is best?",
    "Which channels have the highest response rates, and are those numbers reliable?",
]


def _secret(name):
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name)


@st.cache_resource
def _daily():
    return {"day": date.today().isoformat(), "n": 0}


def _daily_left() -> int:
    d = _daily()
    if d["day"] != date.today().isoformat():
        d["day"], d["n"] = date.today().isoformat(), 0
    return DAILY_CAP - d["n"]


def _short(obj, n=700) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + " …"


_BY = {"gender": "gender", "vehicle_age": "vehicle age", "vehicle_damage": "vehicle damage", "previously_insured": "insurance history",
       "age_band": "age band", "premium_band": "annual premium band", "region": "region", "channel": "sales channel", "driving_license": "driving licence"}
_STRAT = {"top_score": "calling the model's highest-scored customers first", "damaged_and_not_insured": "the simple rule (damaged vehicle, not yet insured)",
          "random": "calling customers at random"}


def _who(f) -> str:
    """Turn a filters dict into words, e.g. 'male customers aged 30 to 40'."""
    f = f or {}
    bits = []
    pre = (" or ".join(g.lower() for g in f["gender"]) + " ") if f.get("gender") else ""
    if f.get("age_min") is not None or f.get("age_max") is not None:
        lo, hi = f.get("age_min"), f.get("age_max")
        bits.append(f"aged {lo} to {hi}" if lo is not None and hi is not None else (f"aged {lo} or older" if lo is not None else f"aged up to {hi}"))
    if f.get("vehicle_age"): bits.append("with a vehicle " + " / ".join(f["vehicle_age"]) + " old")
    if f.get("vehicle_damage"): bits.append("with vehicle damage: " + "/".join(f["vehicle_damage"]))
    if f.get("previously_insured"): bits.append("already insured: " + "/".join(f["previously_insured"]))
    if f.get("premium_min") is not None or f.get("premium_max") is not None: bits.append("within a chosen annual-premium range")
    if f.get("regions"): bits.append("in region " + ", ".join(str(x) for x in f["regions"]))
    if f.get("channels"): bits.append("via sales channel " + ", ".join(str(x) for x in f["channels"]))
    return (pre + "customers" + (" " + ", ".join(bits) if bits else "")) if (bits or pre) else "all customers"


def _did(tool, a) -> str:
    a = a or {}
    who = _who(a.get("filters"))
    if tool == "overall_stats": return f"Counted {who} and how many of them said yes."
    if tool == "segment_rates":
        return f"Compared how often {who} say yes, split by {_BY.get(a.get('by'), a.get('by', 'group'))}."
    if tool == "score_segment": return f"Asked the prediction model how likely {who} are to buy."
    if tool == "expected_buyers":
        return f"Worked out how many buyers to expect from {int(a.get('n_calls', 0)):,} calls to {who} by {_STRAT.get(a.get('strategy'), 'this strategy')}."
    if tool == "call_profiles": return f"Worked out which kinds of customers to phone for {int(a.get('n_calls', 0)):,} calls to {who}."
    if tool == "compare_strategies":
        return f"Compared all three calling strategies for {int(a.get('n_calls', 0)):,} calls to {who}."
    return "Looked something up in the data."


def _found(tool, o) -> str:
    if not isinstance(o, dict): return ""
    if "error" in o: return "That request could not be done: " + str(o["error"])
    p = lambda x: f"{x * 100:.1f}%"
    try:
        if tool == "overall_stats": return f"{o['customers']:,} customers, {o['buyers']:,} said yes ({p(o['response_rate'])})."
        if tool == "segment_rates":
            r = o["rows"][0]
            return f"{len(o['rows'])} groups found. Best: {r['group']} with {p(r['response_rate'])} saying yes ({r['customers']:,} customers)."
        if tool == "score_segment":
            return f"The model gives them an average {p(o['mean_predicted_probability'])} chance of buying; {p(o['share_above_cutoff'])} score above its call-them cutoff."
        if tool == "expected_buyers": return f"About {round(o['expected_buyers']):,} buyers expected ({p(o['hit_rate'])} of calls)."
        if tool == "call_profiles":
            return f"{len(o['profiles'])} customer profile(s) selected, expected to give about {round(o['profiles_expected_buyers']):,} buyers ({p(o['profiles_hit_rate'])})."
        if tool == "compare_strategies":
            return " ".join(f"{_STRAT[x['strategy']].capitalize()}: about {round(x['expected_buyers']):,} buyers." for x in o["ranking"])
    except (KeyError, IndexError, TypeError):
        pass
    return "Got the figures it needed."


def _head(title: str, sub: str = "") -> None:
    """Card title and sub-line, the same markup the other tabs use (app.card_head)."""
    st.markdown(f'<div class="card-title">{html.escape(title)}</div>' + (f'<div class="card-sub">{html.escape(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def _label(text: str) -> None:
    st.markdown(f'<div class="block-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def _set_example(text):
    st.session_state["planner_q"] = text


def _ask():
    q = (st.session_state.get("planner_q") or "").strip()
    st.session_state["planner_run"] = q or None


def _render(res):
    v = res.get("verification") or {}
    status = res["status"]
    if status == "answered" and v.get("ok"):
        badge = f"✅ Every figure checked against the data ({v.get('checked', 0)} numbers)"
    elif status == "model_error":
        badge = "⚠️ The AI service is busy or its free quota is used up. Please try again in a minute."
    elif status == "ungrounded":
        badge = "ℹ️ Answered without looking at the data, so no figures are claimed."
    else:
        badge = "⚠️ Some figures could not be verified. Treat them with care."
    st.markdown(f"**{badge}**")
    st.markdown(res["answer"] or "No answer was produced.")
    for a in v.get("assumptions") or []:
        st.caption(f"Assumption the agent made: {a}")
    st.caption(f"{res['steps']} step(s) · {len(res['trace'])} data lookup(s) · {res['seconds']}s")
    with st.expander(f"How the planner worked this out ({len(res['trace'])} lookups)", expanded=False):
        if not res["trace"]:
            st.write("No data lookups were needed.")
        tech = st.toggle("Show technical details", key="planner_tech") if res["trace"] else False
        for t in res["trace"]:
            failed = isinstance(t["result"], dict) and "error" in t["result"]
            st.markdown(f"**{t['step']}. {_did(t['tool'], t['args'])}**")
            st.caption(("❌ " if failed else "✅ ") + _found(t["tool"], t["result"]))
            if tech:
                st.code(f"{t['tool']}({_short(t['args'], 300)})", language="python")
                st.caption(_short(t["result"]))


def _table_html(out) -> str:
    """First rows of the ranked list as a themed HTML table (Streamlit's own grid is drawn on a canvas, so CSS cannot recolour it)."""
    t = out.head(10).copy()
    t["Score"] = (t["Score"] * 100).round(1).astype(str) + "%"
    cols = [c for c in ("id", "Rank", "Score", "Gender", "Age", "Vehicle_Age", "Vehicle_Damage", "Previously_Insured", "Annual_Premium", "Call") if c in t.columns]
    t = t[cols].rename(columns={"Score": "Chance of buying"})
    return '<div class="pl-wrap">' + t.to_html(index=False, escape=True, classes="pl-table", border=0) + "</div>" + \
           f'<div class="foot">Showing the top {len(t)} of {len(out):,} rows. The download has every row and column.</div>'


def _upload_box():
    """Score a customer file with the model and offer a ranked download. Plain scoring, no AI service involved."""
    import pandas as pd
    with st.container(key="card_planner_score"):
        _head("Score your own customers", "Upload a CSV of customers and get it back ranked by how likely each is to buy, with the best ones marked for calling. "
              "Your file is used only to score it and is not stored.")
        st.caption("Required columns: Gender, Age, Driving_License, Region_Code, Previously_Insured, Vehicle_Age, Vehicle_Damage, Annual_Premium, Policy_Sales_Channel.")
        _label("Your file")
        up = st.file_uploader("Customer file (CSV)", type=["csv"], key="score_up", label_visibility="collapsed")
        if up is None:
            return
        import scoring
        try:
            df = pd.read_csv(up)
        except Exception:
            st.error("That file could not be read as a CSV.")
            return
        problems = scoring.check(df)
        if problems:
            for p in problems:
                st.error(p)
            return
        _label("Your call list")
        n = st.number_input("How many customers can you call?", min_value=1, max_value=len(df), value=max(1, min(5000, len(df) // 10)), step=100, key="score_n")
        scored = scoring.score_file(df)
        sm = scoring.summary(scored, int(n))
        st.markdown(f"Phone the **{sm['calls']:,}** highest-ranked of your **{sm['customers']:,}** customers. "
                    f"The model expects about **{sm['expected_buyers']:,.0f}** buyers (**{sm['hit_rate'] * 100:.1f}%** of those calls), "
                    f"against roughly {sm['average_hit_rate_everyone'] * 100:.1f}% if you called customers at random.")
        st.caption("This is an estimate from the model's calibrated probabilities, not a promise.")
        out = scoring.call_list(scored, int(n))
        st.markdown(_table_html(out), unsafe_allow_html=True)
        st.download_button("Download the ranked list (CSV)", data=out.to_csv(index=False), file_name="ranked_customers.csv", mime="text/csv", key="score_dl")


def tab_planner():
    with st.container(key="planner"):
        _tab_planner()


def _tab_planner():
    key = _secret("GEMINI_API_KEY")
    q = None
    with st.container(key="card_planner_ask"):
        _head("Campaign planner", "Ask a planning question in plain English. The planner looks up the real numbers in your data, and every figure "
              "in its answer is checked against them. Strategy results are measured on customers the model never trained on.")
        if not key:
            st.info("The question box needs a free Gemini key. Add GEMINI_API_KEY to the app's secrets to switch it on.")
        else:
            _label("Try one")
            with st.container(key="planner_examples"):
                for i, ex in enumerate(EXAMPLES):
                    st.button(ex, key=f"ex{i}", on_click=_set_example, args=(ex,), width="stretch")
            _label("Your question")
            st.text_area("Your question", key="planner_q", height=90, max_chars=300, label_visibility="collapsed",
                         placeholder="e.g. I have 8,000 calls. Who should I call first?")
            used = st.session_state.get("planner_used", 0)
            st.button("Ask the planner", type="primary", on_click=_ask, key="planner_go", disabled=used >= SESSION_CAP)
            left_box = st.empty()
            q = st.session_state.pop("planner_run", None)
            if q:
                if used >= SESSION_CAP:
                    st.warning("You've used this session's questions. Refresh the page to start a new session.")
                elif _daily_left() <= 0:
                    st.warning("The planner has reached its daily limit. Please try again tomorrow.")
                else:
                    st.session_state["planner_used"] = used + 1
                    _daily()["n"] += 1
                    import agent  # local import: loads data/model only when the tab is first used
                    with st.spinner("Looking up the data…"):
                        try:
                            res = agent.run_agent(q, key, max_steps=6, max_seconds=60, verbose=False)
                        except Exception:   # never show raw errors (they could carry request details)
                            res = {"status": "model_error", "answer": "", "steps": 0, "seconds": 0, "trace": [], "verification": {}}
                    st.session_state["planner_result"] = {"q": q, **res}
            left_box.caption(f"{max(0, SESSION_CAP - st.session_state.get('planner_used', 0))} question(s) left in this session.")
    res = st.session_state.get("planner_result")
    if res and key:
        with st.container(key="card_planner_answer"):
            _head("Answer", res["q"])
            _render(res)
    _upload_box()
