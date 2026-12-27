"""Phase 3: the verifier. It checks an answer against the tool results the agent actually received. No AI inside.

Every number in the answer must be one of: a number the user supplied, or a number found in a tool result
(a rate may be written as a percentage, a count may be rounded). Anything else is reported as unsupported.
It also reports ASSUMPTIONS: inputs the agent put into a tool call that the user never gave (for example a call budget).
"""
from __future__ import annotations
import re

_TOKEN = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(%|x\b|×|k\b|m\b|million\b|thousand\b)?", re.I)
ASSUMPTION_KEYS = ("n_calls", "age_min", "age_max", "premium_min", "premium_max", "regions", "channels")


def _leaves(obj):
    """Every number inside a tool result: numeric values, and digits inside text values (group labels like '155.0' or '40-49')."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, str):
        for m in re.finditer(r"\d+(?:\.\d+)?", obj.replace(",", "")):
            yield float(m.group())
    elif isinstance(obj, dict):
        for v in obj.values(): yield from _leaves(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj: yield from _leaves(v)


def _claims(text: str):
    """(value, written text, kind) for each number in `text`. kind: 'pct', 'x', or 'plain'; k/million suffixes are expanded."""
    for m in _TOKEN.finditer(text or ""):
        raw, suf = m.group(1).rstrip(","), (m.group(2) or "").lower()        # a comma right after a number is sentence punctuation ("aged 30 to 40, and ...")
        if not raw: continue
        if "," in raw and not re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", raw):
            groups = raw.split(",")
            if any(len(g.split(".")[0]) > 3 for g in groups[1:]):
                yield float("nan"), m.group(0).strip().rstrip(","), "malformed", 0.0, True     # e.g. 16,4786: the digits may match a real figure, but the number is mis-typed
            else:                                                                              # e.g. "ages 30,40": a list of separate numbers
                for g in groups:
                    d0 = len(g.split(".")[1]) if "." in g else 0
                    yield float(g), g, "plain", 0.5 * 10 ** (-d0), (float(g) >= 10 or d0 > 0)
            continue
        try: val = float(raw.replace(",", ""))
        except ValueError: continue
        dec = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** (-dec)                                  # half a unit of the last digit written
        if suf in ("k", "thousand"): val, tol, suf = val * 1000, tol * 1000, ""
        elif suf in ("m", "million"): val, tol, suf = val * 1_000_000, tol * 1_000_000, ""
        kind = "pct" if suf == "%" else "x" if suf in ("x", "×") else "plain"
        yield val, m.group(0).strip(), kind, tol, ("," in raw or "." in raw or kind != "plain" or val >= 10)


def _supported(val: float, kind: str, tol: float, pool: list[float]) -> bool:
    tol += 1e-9
    for v in pool:
        if kind == "pct" and (abs(val - v * 100) <= tol or abs(val - v) <= tol): return True   # 23.8% from 0.2377..., or from a value already in percent
        if kind != "pct" and abs(val - v) <= tol: return True
    return False


def _nearest(val: float, kind: str, pool: list[float]):
    """The tool value closest to a wrong figure, written the way the answer wrote it. Used to help the model correct itself."""
    cands = [x * 100 for x in pool if 0 <= x <= 1.0001] if kind == "pct" else list(pool)
    if not cands: return None
    c = min(cands, key=lambda x: abs(x - val))
    if abs(c - val) > max(1.0, 0.15 * abs(val)): return None
    return f"{c:.1f}%" if kind == "pct" else f"{c:.1f}x" if kind == "x" else (f"{c:,.0f}" if abs(c) >= 100 else f"{c:g}")


def verify(answer: str, goal: str, trace: list[dict]) -> dict:
    allowed_from_goal = {round(c[0], 6) for c in _claims(goal)}
    pool = [x for t in trace for x in _leaves(t.get("result"))]
    unsupported, checked, hints = [], 0, {}
    for val, written, kind, tol, countable in _claims(answer):
        if not countable:                                    # list markers like "1." or "3 strategies" (single small whole numbers)
            continue
        checked += 1
        if kind == "malformed":
            unsupported.append(written); continue
        if round(val, 6) in allowed_from_goal: continue
        if not _supported(val, kind, tol, pool):
            unsupported.append(written)
            h = _nearest(val, kind, pool)
            if h: hints[written] = h
    goal_nums = {c[0] for c in _claims(goal)}
    assumptions = []
    for t in trace:
        args = t.get("args") or {}
        given = [(k, v) for k, v in args.items() if k in ASSUMPTION_KEYS]
        if isinstance(args.get("filters"), dict):
            given += [(k, v) for k, v in args["filters"].items() if k in ASSUMPTION_KEYS]
        for k, v in given:
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, (int, float)) and not isinstance(x, bool) and float(x) not in goal_nums:
                    note = f"{t['tool']} used {k}={x:g}"
                    if note not in assumptions: assumptions.append(note)
    return {"ok": not unsupported, "checked": checked, "unsupported": list(dict.fromkeys(unsupported)), "hints": hints, "assumptions": assumptions}
