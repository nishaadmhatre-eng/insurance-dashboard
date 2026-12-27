"""Phase 1: the agent's tools. Plain, tested functions; no AI inside.

Every tool takes validated inputs, returns a dict with exact (unrounded) numbers, and returns {"error": "..."} instead of raising,
so a bad request from the model comes back as a message it can read. Round only in the final answer.
"""
from __future__ import annotations
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
import predictor as P

HERE = Path(__file__).resolve().parent
MAX_ROWS = 15            # cap on rows a tool may return (keeps the model's context small)
MIN_MEASURE = 200        # a strategy is only measured on at least this many held-out customers
MIN_GROUP = 200          # groups smaller than this are too noisy to rank

# ------------------------------------------------------------------ data + scores (computed once)
def _encode_all(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Vectorised twin of predictor.encode_row (test_tools.py checks they agree)."""
    cols = bundle["feature_columns"]
    X = pd.DataFrame(0.0, index=df.index, columns=cols)
    X["Gender"] = (df["Gender"] == "Male").astype(float)
    X["Age"] = df["Age"].astype(float)
    X["Driving_License"] = df["Driving_License"].astype(float)
    X["Previously_Insured"] = df["Previously_Insured"].astype(float)
    X["Vehicle_Damage"] = (df["Vehicle_Damage"] == "Yes").astype(float)
    X["Annual_Premium"] = df["Annual_Premium"].astype(float)
    X["Vehicle_Age_less_than 1 Year"] = (df["Vehicle_Age"] == "< 1 Year").astype(float)
    X["Vehicle_Age_greater_than 2 Years"] = (df["Vehicle_Age"] == "> 2 Years").astype(float)
    for src, freq, prefix in (("Policy_Sales_Channel", bundle["frequency_channels"], "Policy_Sales_Channel_Category_"),
                              ("Region_Code", bundle["frequency_region"], "Region_Code_Category_")):
        keep = {float(k) for k, v in freq.items() if v}
        cat = df[src].astype(float).map(lambda c: c if c in keep else "Others")
        for c in cols:
            if c.startswith(prefix):
                label = c[len(prefix):]
                X[c] = (cat.astype(str) == label).astype(float) if label == "Others" else (cat == float(label)).astype(float)
    return X


@lru_cache(maxsize=1)
def data() -> pd.DataFrame:
    """The customers, plus `Score` (calibrated purchase probability) and `Holdout` (True for the 20% the model never trained on)."""
    df = pd.read_csv(HERE / "train.csv")
    bundle = P.load_bundle()
    df["Score"] = bundle["model"].predict_proba(_encode_all(df, bundle))[:, 1]
    _, test_idx = train_test_split(df.index, test_size=0.2, stratify=df["Response"], random_state=42)
    df["Holdout"] = df.index.isin(test_idx)
    return df


# ------------------------------------------------------------------ filters
GENDERS, YN = ("Female", "Male"), ("Yes", "No")
FILTER_KEYS = ("gender", "age_min", "age_max", "vehicle_age", "vehicle_damage", "previously_insured",
               "premium_min", "premium_max", "regions", "channels")


def _filter(filters: dict | None) -> tuple[pd.DataFrame | None, str | None]:
    """Validate `filters` and return (matching rows, error). Unknown keys and bad values are errors, never silently ignored."""
    f = dict(filters or {})
    d = data()
    bad = [k for k in f if k not in FILTER_KEYS]
    if bad:
        return None, f"unknown filter(s) {bad}; allowed: {list(FILTER_KEYS)}"
    mask = pd.Series(True, index=d.index)

    def one_of(key, allowed):
        v = f.get(key)
        if v is None:
            return None
        v = [v] if isinstance(v, str) else v
        if not isinstance(v, (list, tuple)) or not v or any(x not in allowed for x in v):
            raise ValueError(f"{key} must be one or more of {list(allowed)}")
        return list(v)

    def number(key, lo, hi):
        v = f.get(key)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"{key} must be a number between {lo} and {hi}")
        return float(v)

    try:
        if (v := one_of("gender", GENDERS)): mask &= d["Gender"].isin(v)
        if (v := one_of("vehicle_age", P.VEHICLE_AGES)): mask &= d["Vehicle_Age"].isin(v)
        if (v := one_of("vehicle_damage", YN)): mask &= d["Vehicle_Damage"].isin(v)
        if (v := one_of("previously_insured", YN)): mask &= d["Previously_Insured"].isin([1 if x == "Yes" else 0 for x in v])
        a0, a1 = number("age_min", 18, 100), number("age_max", 18, 100)
        if a0 is not None: mask &= d["Age"] >= a0
        if a1 is not None: mask &= d["Age"] <= a1
        if a0 is not None and a1 is not None and a0 > a1: raise ValueError("age_min is greater than age_max")
        p0, p1 = number("premium_min", 0, 1e7), number("premium_max", 0, 1e7)
        if p0 is not None: mask &= d["Annual_Premium"] >= p0
        if p1 is not None: mask &= d["Annual_Premium"] <= p1
        for key, col in (("regions", "Region_Code"), ("channels", "Policy_Sales_Channel")):
            v = f.get(key)
            if v is not None:
                if not isinstance(v, (list, tuple)) or not v or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v):
                    raise ValueError(f"{key} must be a list of numbers")
                known = set(d[col].astype(float).unique())
                missing = [x for x in v if float(x) not in known]
                if missing: raise ValueError(f"unknown {key}: {missing}")
                mask &= d[col].astype(float).isin([float(x) for x in v])
    except ValueError as e:
        return None, str(e)
    return d[mask], None


def _rate(df: pd.DataFrame) -> dict:
    n = int(len(df))
    return {"customers": n, "buyers": int(df["Response"].sum()), "response_rate": float(df["Response"].mean()) if n else None}


BASE_RATE = None   # filled lazily: response rate of ALL customers
def _base() -> float:
    global BASE_RATE
    if BASE_RATE is None:
        BASE_RATE = float(data()["Response"].mean())
    return BASE_RATE


# ------------------------------------------------------------------ tool 1
def overall_stats(filters: dict | None = None) -> dict:
    """Customers, buyers and response rate for the customers matching `filters` (none = everyone), compared with all customers."""
    d, err = _filter(filters)
    if err: return {"error": err}
    if len(d) == 0: return {"error": "no customers match those filters"}
    out = _rate(d)
    out.update(share_of_all_customers=len(d) / len(data()), all_customers_response_rate=_base(), lift_vs_all=out["response_rate"] / _base())
    return out


# ------------------------------------------------------------------ tool 2
BY = ("gender", "vehicle_age", "vehicle_damage", "previously_insured", "age_band", "premium_band", "region", "channel", "driving_license")


def segment_rates(by: str, filters: dict | None = None, sort: str = "response_rate", top: int = 10) -> dict:
    """Response rate for each group of one attribute (e.g. by='channel'), optionally inside `filters`. Groups under 200 customers are left out."""
    if by not in BY: return {"error": f"by must be one of {list(BY)}"}
    if sort not in ("response_rate", "customers", "buyers"): return {"error": "sort must be response_rate, customers or buyers"}
    if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= MAX_ROWS: return {"error": f"top must be a whole number from 1 to {MAX_ROWS}"}
    d, err = _filter(filters)
    if err: return {"error": err}
    if len(d) == 0: return {"error": "no customers match those filters"}
    if by == "age_band":
        key = pd.cut(d["Age"], [19, 29, 39, 49, 59, 69, 85], labels=["20-29", "30-39", "40-49", "50-59", "60-69", "70-85"]).astype(str)
    elif by == "premium_band":
        q = data()["Annual_Premium"].quantile([.25, .5, .75]).tolist()
        key = pd.cut(d["Annual_Premium"], [-np.inf] + q + [np.inf], labels=[f"low (<= {q[0]:.0f})", f"mid-low ({q[0]:.0f}-{q[1]:.0f})", f"mid-high ({q[1]:.0f}-{q[2]:.0f})", f"high (> {q[2]:.0f})"]).astype(str)
    else:
        col = {"gender": "Gender", "vehicle_age": "Vehicle_Age", "vehicle_damage": "Vehicle_Damage", "previously_insured": "Previously_Insured",
               "region": "Region_Code", "channel": "Policy_Sales_Channel", "driving_license": "Driving_License"}[by]
        key = d[col].astype(int).astype(str) if col in ("Region_Code", "Policy_Sales_Channel") else d[col].astype(str)   # ids print as 155, not 155.0
    g = d.groupby(key)["Response"].agg(customers="size", buyers="sum").reset_index().rename(columns={"Response": "group"})
    g.columns = ["group", "customers", "buyers"]
    g = g[g["customers"] >= MIN_GROUP]
    if g.empty: return {"error": f"every group has fewer than {MIN_GROUP} customers; widen the filters"}
    g["response_rate"] = g["buyers"] / g["customers"]
    g["lift_vs_all"] = g["response_rate"] / _base()
    g = g.sort_values(sort, ascending=False).head(top)
    return {"by": by, "groups_returned": int(len(g)), "rows": g.to_dict("records")}


# ------------------------------------------------------------------ tool 3
def score_segment(filters: dict | None = None) -> dict:
    """What the prediction model thinks of this group: average score, share above the model's cut-off, and the real response rate beside it."""
    d, err = _filter(filters)
    if err: return {"error": err}
    if len(d) == 0: return {"error": "no customers match those filters"}
    return {"customers": int(len(d)), "mean_predicted_probability": float(d["Score"].mean()), "actual_response_rate": float(d["Response"].mean()),
            "share_above_cutoff": float((d["Score"] >= P.THRESHOLD).mean()), "cutoff": P.THRESHOLD}


# ------------------------------------------------------------------ tools 4 + 5
STRATEGIES = ("random", "top_score", "damaged_and_not_insured")
# plain-English meaning of each strategy (no digits on purpose: the verifier treats every digit in a tool result as a known figure)
HOW_IT_WORKS = {
    "top_score": "Score every customer with the prediction model, then phone the customers with the highest scores first (the ones the model thinks are most likely to buy).",
    "damaged_and_not_insured": "A simple rule with no model: phone only customers whose vehicle has been damaged and who are not yet insured.",
    "random": "Phone customers picked at random, with no targeting. This is the baseline to compare against.",
}


def _hit_rate(strategy: str, frac: float, pool: pd.DataFrame) -> dict:
    """Pick the `frac` share of the pool a strategy would call, and measure it on the 20% the model never saw."""
    h = pool[pool["Holdout"]]
    k = max(1, int(round(frac * len(h))))
    note = None
    if strategy == "random":
        sel = h                                    # the average of everyone = the expected result of random calling
    elif strategy == "top_score":
        sel = h.nlargest(k, "Score")
    else:
        sel = h[(h["Vehicle_Damage"] == "Yes") & (h["Previously_Insured"] == 0)]
        if len(sel) == 0: return {"error": "nobody in this group is damaged and not insured"}
        if len(sel) < k: note = f"only {len(sel) / len(h):.0%} of this group fits the rule, so fewer calls than requested are covered by it"
        # a random pick from the rule's group succeeds, on average, at the group's own rate: use all of it (no sampling noise)
    return {"hit_rate": float(sel["Response"].mean()), "sample_size": int(len(sel)), "note": note,
            "covered_share": float(min(1.0, len(sel) / k)) if strategy == "damaged_and_not_insured" else 1.0}


def expected_buyers(n_calls: int, strategy: str, filters: dict | None = None) -> dict:
    """Expected buyers if you phone `n_calls` customers (chosen from those matching `filters`) using one strategy. Measured on held-out customers."""
    if strategy not in STRATEGIES: return {"error": f"strategy must be one of {list(STRATEGIES)}"}
    if isinstance(n_calls, bool) or not isinstance(n_calls, int) or n_calls < 1: return {"error": "n_calls must be a whole number of at least 1"}
    pool, err = _filter(filters)
    if err: return {"error": err}
    if len(pool) == 0: return {"error": "no customers match those filters"}
    if n_calls > len(pool): return {"error": f"only {len(pool)} customers match those filters, so {n_calls} calls is not possible"}
    if int(pool["Holdout"].sum()) < 2000: return {"error": "too few customers in this group to measure a strategy reliably; widen the filters"}
    hold = int(pool["Holdout"].sum())
    need = int(np.ceil(MIN_MEASURE * len(pool) / hold))
    if strategy != "random" and n_calls < need:
        return {"error": f"{n_calls} calls is too few to measure reliably in this group (the result would rest on fewer than {MIN_MEASURE} customers); use at least {need} calls or widen the filters"}
    r = _hit_rate(strategy, n_calls / len(pool), pool)
    if "error" in r: return r
    base = float(pool["Response"].mean())
    covered = r["covered_share"]
    out = {"strategy": strategy, "how_it_works": HOW_IT_WORKS[strategy], "n_calls": n_calls, "customers_in_pool": int(len(pool)), "hit_rate": r["hit_rate"], "expected_buyers": r["hit_rate"] * n_calls * covered
           if strategy == "damaged_and_not_insured" else r["hit_rate"] * n_calls,
           "random_calling_hit_rate": base, "lift_vs_random": r["hit_rate"] / base if base else None, "measured_on_customers": r["sample_size"]}
    if r["note"]: out["note"] = r["note"]
    return out


def compare_strategies(n_calls: int, filters: dict | None = None) -> dict:
    """Run every strategy for the same call budget and rank them by expected buyers."""
    rows = []
    for s in STRATEGIES:
        r = expected_buyers(n_calls, s, filters)
        if "error" in r: return r
        rows.append({k: r[k] for k in ("strategy", "how_it_works", "hit_rate", "expected_buyers", "lift_vs_random")} | ({"note": r["note"]} if "note" in r else {}))
    rows.sort(key=lambda x: -x["expected_buyers"])
    return {"n_calls": n_calls, "best_strategy": rows[0]["strategy"], "ranking": rows}


# ------------------------------------------------------------------ tool 6: who to call, as plain-language customer profiles
def _profile_X(d: pd.DataFrame) -> np.ndarray:
    age_ord = d["Vehicle_Age"].map({"< 1 Year": 0, "1-2 Year": 1, "> 2 Years": 2}).astype(float)
    return np.column_stack([(d["Vehicle_Damage"] == "Yes").astype(float), d["Previously_Insured"].astype(float), d["Age"].astype(float), age_ord,
                            d["Annual_Premium"].astype(float), (d["Gender"] == "Male").astype(float)])


@lru_cache(maxsize=1)
def _profile_tree():
    """A small decision tree on 6 easy-to-read facts, trained ONLY on customers outside the held-out 20%."""
    from sklearn.tree import DecisionTreeClassifier
    d = data()
    tr = ~d["Holdout"].to_numpy()
    return DecisionTreeClassifier(max_depth=7, min_samples_leaf=1000, random_state=0).fit(_profile_X(d)[tr], d["Response"].to_numpy()[tr])


_VEH = {frozenset({0}): "a vehicle under 1 year old", frozenset({1}): "a vehicle 1 to 2 years old", frozenset({2}): "a vehicle over 2 years old",
        frozenset({0, 1}): "a vehicle of 2 years or less", frozenset({1, 2}): "a vehicle at least 1 year old"}


def _leaf_text(tree, leaf: int) -> str:
    """Read the path from the root to a leaf as plain English."""
    t = tree.tree_
    parent = {}
    for node in range(t.node_count):
        for child, went_left in ((t.children_left[node], True), (t.children_right[node], False)):
            if child != -1: parent[child] = (node, went_left)
    lim = {0: [-1.0, 2.0], 1: [-1.0, 2.0], 2: [-1e9, 1e9], 3: [-1.0, 3.0], 4: [-1e9, 1e9], 5: [-1.0, 2.0]}              # (lo, hi] allowed range per feature
    node = leaf
    while node in parent:
        p, left = parent[node]; f, thr = int(t.feature[p]), float(t.threshold[p])
        if left: lim[f][1] = min(lim[f][1], thr)
        else: lim[f][0] = max(lim[f][0], thr)
        node = p
    bits = []
    if lim[0][0] >= 0.5: bits.append("have a damaged vehicle")
    elif lim[0][1] <= 0.5: bits.append("have no vehicle damage")
    if lim[1][0] >= 0.5: bits.append("are already insured")
    elif lim[1][1] <= 0.5: bits.append("are not yet insured")
    lo, hi = lim[2]
    if lo > -1e8 and hi < 1e8: bits.append(f"are aged {int(np.floor(lo)) + 1} to {int(np.floor(hi))}")
    elif lo > -1e8: bits.append(f"are aged {int(np.floor(lo)) + 1} or older")
    elif hi < 1e8: bits.append(f"are aged {int(np.floor(hi))} or younger")
    cats = frozenset(c for c in (0, 1, 2) if lim[3][0] < c <= lim[3][1])
    if cats in _VEH: bits.append("have " + _VEH[cats])
    if lim[5][0] >= 0.5: bits.append("are male")
    elif lim[5][1] <= 0.5: bits.append("are female")
    lo, hi = lim[4]
    if lo > -1e8 and hi < 1e8: bits.append(f"pay an annual premium between {int(np.floor(lo)) + 1:,} and {int(np.floor(hi)):,}")
    elif lo > -1e8: bits.append(f"pay an annual premium above {int(np.floor(lo)):,}")
    elif hi < 1e8: bits.append(f"pay an annual premium of {int(np.floor(hi)):,} or less")
    return ("Customers who " + ", ".join(bits)) if bits else "Any customer"


def call_profiles(n_calls: int, filters: dict | None = None) -> dict:
    """Who to phone, as plain-language customer profiles (best first), each with its measured hit rate; also the strategy comparison."""
    if isinstance(n_calls, bool) or not isinstance(n_calls, int) or n_calls < 1: return {"error": "n_calls must be a whole number of at least 1"}
    cmp_ = compare_strategies(n_calls, filters)
    if "error" in cmp_: return cmp_
    pool, _ = _filter(filters)
    pool = pool.assign(Leaf=_profile_tree().apply(_profile_X(pool)))
    rows = []
    for lf, g in pool.groupby("Leaf"):
        h, tr = g[g["Holdout"]], g[~g["Holdout"]]
        if len(h) < 100 or len(tr) == 0: continue
        rows.append({"leaf": int(lf), "size": int(len(g)), "train_rate": float(tr["Response"].mean()), "hit": float(h["Response"].mean())})
    rows.sort(key=lambda r: -r["train_rate"])           # choose by the training rate, then MEASURE on held-out customers
    left, out, total = n_calls, [], 0.0
    for r in rows:
        if left <= 0: break
        take = min(left, r["size"]); left -= take
        total += take * r["hit"]
        out.append({"profile": _leaf_text(_profile_tree(), r["leaf"]), "customers_with_this_profile": r["size"], "calls_to_make_here": take,
                    "hit_rate": r["hit"], "expected_buyers": take * r["hit"]})
    if left > 0: return {"error": "these profiles cannot fill that many calls with reliable measurements; use fewer calls or widen the filters"}
    by = {r["strategy"]: r for r in cmp_["ranking"]}
    return {"n_calls": n_calls, "profiles": out[:MAX_ROWS], "more_profiles_not_shown": max(0, len(out) - MAX_ROWS), "profiles_expected_buyers": total, "profiles_hit_rate": total / n_calls,
            "model_scoring_expected_buyers": by["top_score"]["expected_buyers"], "model_scoring_hit_rate": by["top_score"]["hit_rate"],
            "random_expected_buyers": by["random"]["expected_buyers"],
            "how_to_get_the_exact_list": "Scoring the customer file with the model gives the best list. The Planner page has a box to upload a customer file and download it ranked."}


TOOLS = {f.__name__: f for f in (overall_stats, segment_rates, score_segment, expected_buyers, compare_strategies, call_profiles)}

# ------------------------------------------------------------------ what the model is shown
_F = {"type": "OBJECT", "description": "Optional. Keys (all optional): " + ", ".join(FILTER_KEYS) + ". Lists for gender/vehicle_age/vehicle_damage/previously_insured/regions/channels; numbers for age and premium bounds.",
      "properties": {"gender": {"type": "ARRAY", "items": {"type": "STRING", "enum": list(GENDERS)}},
                     "age_min": {"type": "NUMBER"}, "age_max": {"type": "NUMBER"},
                     "vehicle_age": {"type": "ARRAY", "items": {"type": "STRING", "enum": P.VEHICLE_AGES}},
                     "vehicle_damage": {"type": "ARRAY", "items": {"type": "STRING", "enum": list(YN)}},
                     "previously_insured": {"type": "ARRAY", "items": {"type": "STRING", "enum": list(YN)}},
                     "premium_min": {"type": "NUMBER"}, "premium_max": {"type": "NUMBER"},
                     "regions": {"type": "ARRAY", "items": {"type": "NUMBER"}}, "channels": {"type": "ARRAY", "items": {"type": "NUMBER"}}}}
TOOL_SPEC = [{"functionDeclarations": [
    {"name": "overall_stats", "description": "Customers, buyers and response rate for a group (no filters = all customers), with lift versus everyone.",
     "parameters": {"type": "OBJECT", "properties": {"filters": _F}}},
    {"name": "segment_rates", "description": "Compare groups of ONE attribute: response rate, customers and lift for each group, best first. Use it to find which channels, regions, age bands etc. say yes most.",
     "parameters": {"type": "OBJECT", "properties": {"by": {"type": "STRING", "enum": list(BY)}, "filters": _F,
                    "sort": {"type": "STRING", "enum": ["response_rate", "customers", "buyers"]}, "top": {"type": "INTEGER", "description": f"1 to {MAX_ROWS}"}}, "required": ["by"]}},
    {"name": "score_segment", "description": "How the prediction model scores a group: mean predicted probability, share above the model's cut-off, and the actual response rate for comparison.",
     "parameters": {"type": "OBJECT", "properties": {"filters": _F}}},
    {"name": "expected_buyers", "description": "Expected buyers if n_calls customers are phoned using one strategy, measured on customers the model never trained on. Strategies: random, top_score (model's highest scores), damaged_and_not_insured (simple rule).",
     "parameters": {"type": "OBJECT", "properties": {"n_calls": {"type": "INTEGER"}, "strategy": {"type": "STRING", "enum": list(STRATEGIES)}, "filters": _F}, "required": ["n_calls", "strategy"]}},
    {"name": "compare_strategies", "description": "Run all three call strategies for the same budget and rank them by expected buyers.",
     "parameters": {"type": "OBJECT", "properties": {"n_calls": {"type": "INTEGER"}, "filters": _F}, "required": ["n_calls"]}},
    {"name": "call_profiles", "description": "WHO to phone for a given number of calls: plain-language customer profiles (for example 'customers who have a damaged vehicle and are not yet insured'), best first, with how many calls to make in each, each profile's measured hit rate and expected buyers, plus what scoring every customer with the model would achieve. Use it whenever the user asks who to call or what to target.",
     "parameters": {"type": "OBJECT", "properties": {"n_calls": {"type": "INTEGER"}, "filters": _F}, "required": ["n_calls"]}},
]}]
