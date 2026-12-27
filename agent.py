"""Phase 2: the agent loop with guardrails.

    python agent.py "your goal"                     (needs GEMINI_API_KEY in the environment)
    python agent.py --max-steps 4 --max-seconds 45 "your goal"

Guardrails (each one ends the run honestly instead of hanging or guessing):
  1. step limit            - at most `max_steps` rounds of model -> tools
  2. time limit            - at most `max_seconds` of wall-clock time for the whole run
  3. repeat guard          - the same tool with the same arguments three times = the agent is stuck, stop
  4. verifier              - every number in the answer must come from the user or from a tool result; otherwise the answer is sent back once, then flagged
  5. result size cap       - a tool result is cut to MAX_RESULT_CHARS before the model sees it
"""
import argparse, json, os, re, sys, threading, time
from pathlib import Path
import requests
import tools as T
from verifier import verify

BASE = os.environ.get("GEMINI_BASE", "https://generativelanguage.googleapis.com/v1beta")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
MAX_RESULT_CHARS = 4000
RETRY_WAIT = 2          # seconds, multiplied by the attempt number (503 = "overloaded", usually clears in a few seconds)
SYSTEM = ("You are a careful analyst for a vehicle-insurance cross-sell dataset (381,109 customers; 'response' means the customer bought). "
          "Get EVERY number from a tool, never from memory or your own arithmetic. If a tool returns an error, read it, fix the request or tell the user. "
          "Never change what the user asked for: if a value is not allowed, say so instead of substituting another. "
          "Say that strategy results are measured on customers the model never trained on, and give the number of calls. "
          "WHEN NOT TO USE TOOLS: for definitions or general concepts (what does cross-sell mean, what is a threshold) answer directly in plain words with no tool and no figures from the data. "
          "ONLY HISTORICAL DATA: you cannot forecast the future. If asked what will happen next month or next quarter, say plainly that you cannot forecast, then offer the historical figure if useful. "
          "MISSING INPUTS: if the user asks who to call, or which strategy, but gives no number of calls, do NOT call tools yet: ask how many calls they can make (do not suggest a number yourself: any figure you state must come from the user or a tool). "
          "If you proceed anyway, say in the first sentence which value you assumed. "
          "When you rank groups, mention how many customers a group has if it is small. "
          "PLAIN LANGUAGE: the reader is a business user, not a data scientist. Never use code names such as top_score or damaged_and_not_insured: say what the strategy does in plain words, using the how_it_works text from the tool. "
          "WHO TO CALL / WHICH STRATEGY (when the user gives a number of calls): call call_profiles; if they asked which strategy, also call compare_strategies. Never tell the user to score customers one by one. "
          "Answer end to end in one reply, so no follow-up is needed: say who to phone in concrete terms (the customer profiles from call_profiles, with how many calls to make in each and the hit rate), "
          "then give the expected buyers, and compare with the model-scoring figure and random calling. Be honest that the profiles are a simple, readable version and that scoring the whole customer file with the model does better (give both hit rates); "
          "tell them the Planner page has an upload box where they can add their customer file and download it ranked, ready to call. "
          "STYLE: write like a thoughtful colleague: a direct answer first, then short natural paragraphs. Do not number the parts of your answer or label them (1), (2). "
          "Use a short bullet list only when you are really listing several items (for example several profiles), and never for a simple answer. "
          "Round buyers to whole numbers and rates to one decimal place. Keep the final answer short.")

class ModelError(RuntimeError):
    timed_out = False
    daily = False        # True when Gemini says the DAILY free quota is used up (waiting a minute will not help)

# Free-tier Gemini allows about 15 requests per minute and a few hundred per day. One question can make several requests in a few seconds,
# so every request waits until MIN_GAP seconds have passed since the previous one (only against the real Google service; fake test servers are not slowed).
MIN_GAP = float(os.environ["GEMINI_MIN_GAP"]) if "GEMINI_MIN_GAP" in os.environ else None      # None = 4.5 s against Google, none against a local fake server
STATS = {"requests": 0}                      # requests sent so far in this process (run_eval uses it to stay inside a daily budget)
_gate = {"lock": threading.Lock(), "last": 0.0}


def _throttle():
    with _gate["lock"]:
        gap = MIN_GAP if MIN_GAP is not None else (4.5 if "googleapis.com" in BASE else 0.0)
        wait = _gate["last"] + gap - time.monotonic()
        if wait > 0: time.sleep(wait)
        _gate["last"] = time.monotonic()

# ---------------------------------------------------------------- talking to the model
def call_model(contents, key, timeout, use_tools=True):
    body = {"system_instruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1000}}
    if use_tools: body["tools"] = T.TOOL_SPEC
    for attempt in range(3):
        _throttle(); STATS["requests"] += 1
        try:
            r = requests.post(f"{BASE}/models/{MODEL}:generateContent", params={"key": key}, json=body, timeout=max(1, timeout))
        except requests.Timeout as e:
            err = ModelError("the model did not answer in time"); err.timed_out = True
            raise err from e
        except requests.RequestException as e:
            raise ModelError(f"could not reach the model ({type(e).__name__})") from e        # never include the URL: it carries the key
        if r.status_code == 429:
            if re.search(r"PerDay|per day", r.text, re.I):
                err = ModelError("model error HTTP 429: the daily free quota is used up (daily quota). It resets once a day; retrying now will not help."); err.daily = True
                raise err
            m = re.search(r'retryDelay"?\s*:\s*"?(\d+(?:\.\d+)?)s', r.text)
            pause = float(m.group(1)) + 1 if m else 0
            if attempt < 2 and 0 < pause <= min(30, timeout - 2):        # the per-minute limit: wait as Google asks, once or twice, then continue
                time.sleep(pause); continue
            break
        if r.status_code not in (500, 503): break
        time.sleep(RETRY_WAIT * (attempt + 1))
    if r.status_code != 200:
        raise ModelError(f"model error HTTP {r.status_code}: {r.text[:200]}")                # the response body never contains the key
    try:
        return r.json()["candidates"][0]["content"]
    except (KeyError, IndexError, ValueError) as e:
        raise ModelError("the model sent an empty or unreadable reply") from e

# ---------------------------------------------------------------- guardrail helpers
def _clip(out: dict) -> dict:
    s = json.dumps(out, default=str)
    return out if len(s) <= MAX_RESULT_CHARS else {"error": "result too large; ask for fewer groups (smaller top) or add filters", "size": len(s)}

# ---------------------------------------------------------------- the loop
def run_agent(goal, key, max_steps=6, max_seconds=90, verbose=True):
    """Returns {"status", "answer", "steps", "seconds", "trace"}.  status: answered | unverified | ungrounded | step_limit | time_limit | stuck | model_error"""
    t0 = time.monotonic()
    left = lambda: max_seconds - (time.monotonic() - t0)
    contents, trace, seen, warned = [{"role": "user", "parts": [{"text": goal}]}], [], {}, False

    def done(status, answer, steps, verification=None):
        return {"status": status, "answer": answer, "steps": steps, "seconds": round(time.monotonic() - t0, 1), "trace": trace,
                "verification": verification or verify("", goal, trace)}

    for step in range(1, max_steps + 1):
        if left() <= 0:
            return done("time_limit", f"Stopped: the {max_seconds}s time limit was reached before the agent finished.", step - 1)
        try:
            parts = call_model(contents, key, timeout=min(60, left())).get("parts", [])
        except ModelError as e:
            if e.timed_out and left() <= 1:      # the request was cut short by the overall time limit, not by a model fault
                return done("time_limit", f"Stopped: the {max_seconds}s time limit was reached before the agent finished.", step - 1)
            return done("model_error", f"Stopped: {e}.", step - 1)
        contents.append({"role": "model", "parts": parts})
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            answer = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not answer:
                return done("model_error", "Stopped: the model sent an empty answer.", step)
            v = verify(answer, goal, trace)
            if not v["ok"]:                                                    # some numbers are not in the user's question or any tool result
                if not warned:
                    warned = True
                    contents.append({"role": "user", "parts": [{"text": "These figures in your answer are not in any tool result: " + ", ".join(f"{u} (the closest tool value is {v['hints'][u]})" if u in v["hints"] else u for u in v["unsupported"]) +
                                     ". Rewrite the answer copying the exact tool values (rounded normally, not cut off), or remove those figures."}]})
                    if verbose: print(f"step {step}: answer rejected, unsupported figures {v['unsupported']} - asking again")
                    continue
                if not trace:
                    return done("ungrounded", "I can't answer that reliably: I have no tool result to take numbers from. Try asking about the customer data directly.", step, v)
                return done("unverified", answer + "\n\nWarning: these figures could not be verified against the data: " + ", ".join(v["unsupported"]) + ".", step, v)
            return done("answered", answer, step, v)
        results = []
        for c in calls:
            sig = json.dumps([c["name"], c.get("args", {})], sort_keys=True, default=str)
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] >= 3:
                return done("stuck", f"Stopped: the agent kept repeating the same request ({c['name']}) and was not getting anywhere.", step)
            fn, args = T.TOOLS.get(c["name"]), c.get("args", {})
            if seen[sig] == 2:                          # same call again: do not burn a step, point the model at the earlier result
                out = {"error": "You already made this exact call and its result is earlier in this conversation. Use that result and answer the user now."}
            else:
                try: out = fn(**args) if fn else {"error": f"unknown tool {c['name']}"}
                except TypeError as e: out = {"error": f"bad arguments: {e}"}
            out = _clip(out)
            trace.append({"step": step, "tool": c["name"], "args": args, "result": out})
            if verbose: print(f"step {step}: {c['name']}({args}) -> " + (f"ERROR: {out['error']}" if "error" in out else "ok"))
            results.append({"functionResponse": {"name": c["name"], "response": out}})
        contents.append({"role": "user", "parts": results})
    stop = f"Stopped: the {max_steps}-step limit was reached before the agent finished."
    if trace and left() > 5:                      # out of steps: ask once, without tools, for the best answer the results so far allow
        contents[-1]["parts"].append({"text": "You are out of steps. Using ONLY the tool results above, give the user your best short answer now and say what you could not finish. Do not call tools."})
        try:
            parts = call_model(contents, key, timeout=min(30, left()), use_tools=False).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            v = verify(text, goal, trace)
            if text and v["ok"]:
                return done("step_limit", text + "\n\n(Partial answer: the agent ran out of steps.)", max_steps, v)
        except ModelError:
            pass
    return done("step_limit", stop, max_steps)

def save_trace(result, goal, folder="traces"):
    Path(folder).mkdir(exist_ok=True)
    p = Path(folder) / f"run_{int(time.time())}.json"
    p.write_text(json.dumps({"goal": goal, **result}, indent=1, default=str), encoding="utf-8")
    return p

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ask the campaign agent a question.")
    ap.add_argument("goal", nargs="*", help="put the question in quotes")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-seconds", type=int, default=90)
    ap.add_argument("--save", action="store_true", help="write the full trace to traces/run_<time>.json")
    a = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY") or sys.exit("Set GEMINI_API_KEY first (in Windows: set GEMINI_API_KEY=your_key).")
    goal = " ".join(a.goal) or "I can make 5,000 calls. Which strategy should I use and how many buyers can I expect?"
    res = run_agent(goal, key, a.max_steps, a.max_seconds)
    print("\n" + res["answer"])
    for note in res["verification"]["assumptions"]:
        print(f"\nNote: the agent assumed an input you did not give ({note}). Check that it is what you meant.")
    print(f"\n[{res['status']} | {res['steps']} step(s) | {res['seconds']}s | {len(res['trace'])} tool call(s)]")
    if a.save: print("trace saved to", save_trace(res, goal))
