# Cross-Sell Insights: a dashboard and a campaign-planning AI agent

An interactive dashboard that shows **which health-insurance customers say yes to a vehicle-insurance cross-sell**, scores a single customer with a calibrated prediction model, and answers campaign-planning questions in plain English ("I have 5,000 calls. Who should I phone?") with an AI agent whose every figure is checked against the data.

**Live app:** [ADD YOUR STREAMLIT LINK HERE] &nbsp;|&nbsp; **Built with:** Python, Streamlit, Plotly, XGBoost, scikit-learn, Gemini (free tier)

> This README is for the **`planner` branch**. The `main` branch holds the same dashboard without the Planner tab and the agent.

---

## The problem

An insurer has **381,109 customers who already hold its health insurance**. It is now cross-selling **vehicle insurance** to them, and each sales call costs money. Only **12.3%** of customers say yes (46,710 of 381,109), so calling at random wastes most calls.

The questions this project answers:

1. **Who says yes?** What separates the customers who buy from those who do not?
2. **How likely is one particular customer to buy?** A trustworthy probability, not just a yes/no flag.
3. **Where should a limited calling budget go?** (The agentic part, see the Planner section.)

## The process (from the modelling notebook)

The full workflow lives in `Insurance_model_.ipynb`. In short:

1. **Held-out test set first.** 20% of customers (76,222) were set aside before any analysis, and used only once at the end to check the final model.
2. **Exploratory analysis.** The target is heavily imbalanced (about 87% no, 13% yes). `Annual_Premium` and `Age` are right-skewed; `Vintage` (customer loyalty) is symmetric and makes no difference to response. `Region_Code` and `Policy_Sales_Channel` have 50+ categories, so only the top 5 of each were kept and the rest grouped as "Others" to avoid noise.
3. **What the data says.**
   - Customers who are **not already insured** are about 22 points more likely to buy than those who are.
   - Customers whose **vehicle was damaged in the past** buy far more (25.0% if also uninsured, versus 0.5% with no damage).
   - **Older vehicles** and **male** customers buy more.
   - **Loyalty (vintage) does not matter** for this cross-sell.
   - In other words, the customers most likely to buy are also the higher-risk ones, so the current cross-sell is not as effective as it could be.
4. **Feature engineering.** Two-category fields were encoded by hand (so 0/1 meaning is tracked), the rest dummy-encoded (k-1 dummies), numbers scaled using training data only. Multicollinearity was checked with VIF (all below 5). Features were then pruned one at a time by p-value (above 0.05 removed): `Vintage` and one region dummy were dropped.
5. **Models built and compared:**

| Model | What changed | Result |
|---|---|---|
| 1. Logistic regression | Nothing for the imbalance | ROC-AUC 0.846, but **recall for buyers was 0**: it predicted "no" for everyone |
| 2. Logistic regression + optimal threshold | Decision threshold from Youden's J (0.138) instead of 0.5 | Buyer recall **0.91**, precision 0.28 |
| 3. GLM (binomial) | Same threshold | Identical to model 2, so dropped |
| 4. XGBoost + class weights | Weight on the minority class | ROC-AUC **0.855**, buyer recall 0.93; threshold tuning added nothing |

6. **Calibration.** Because the app shows a *probability*, calibration matters as much as ROC-AUC. Logistic regression had better Brier score and log loss than raw XGBoost, but its calibration curve broke down at higher scores while XGBoost was consistently overconfident. Both were recalibrated with sigmoid and isotonic methods, and the **isotonic-calibrated XGBoost** gave the best calibration curve together with the best precision/recall, ROC-AUC, Brier and log loss. It became the final model.
7. **Check for overfitting.** On the untouched 20% hold-out the final model scored similarly to validation, so it generalises.

## The result

| Final model: isotonic-calibrated XGBoost, on 76,222 unseen customers | Value |
|---|---|
| ROC-AUC | **0.858** |
| Brier score | 0.088 |
| Log loss | 0.268 |
| Recall for buyers (at the optimal threshold) | 0.93 (93 of every 100 buyers are flagged) |
| Precision for buyers | 0.29 (about 3 in 10 flagged customers buy; the base rate is 12.3%) |

The threshold is a business choice: a low one (used here) catches nearly every buyer but also calls many non-buyers; a higher one saves calls but misses buyers. The model is exported as `final_xgb_isotonic_model.joblib` and loaded by the app.

## The dashboard

| Tab | What you get |
|---|---|
| **Overview** | Headline numbers, loyalty, untapped market, vehicle age, insurance history x vehicle damage. Filters in the sidebar. |
| **Customer Insights** | Response by age, gender and annual premium. |
| **Channels & Regions** | Top sales channels and regions. |
| **Predict Purchase** | Describe one customer and get a calibrated probability of buying. |
| **Planner** | Ask a planning question in plain English, or upload a customer file and download it ranked, with the best customers marked for calling. |
| **Ask the data** (chat button) | A chatbot that explains the dashboard (including the Planner), answers from the data and can set filters for you. Works without an AI key too. |

Light and dark themes (dark by default), mobile friendly.

## Why an agent on top of the model?

The model answers "how likely is *this* customer to buy?". A manager asks "I can make 5,000 calls, who do I phone and what will I get?". The Planner closes that gap: a Gemini model decides which questions to ask of the data, a set of tools returns exact numbers, and a verifier rejects any figure that did not come from the question or a tool.

## Deployment

- **Two Streamlit Community Cloud apps, one repository.** `main` runs the dashboard; the `planner` branch runs the dashboard plus the Planner tab at its own address. `main` is untouched by planner work.
- The model is loaded from the `.joblib` file; `scikit-learn` is pinned to 1.6.1 (the version it was saved with) and `requests` is used for the Gemini calls.
- The Gemini key lives only in **Settings, Secrets** (`GEMINI_API_KEY = "..."`), never in the repo.
- Free-tier protection: the Planner allows 5 questions per visit and 80 a day; the chatbot 50 per visit and 400 a day. When the AI quota is used up the apps say so instead of failing.

## The planner agent

```mermaid
flowchart LR
    Q[Plain-English question] --> A[Agent loop<br/>Gemini function calling]
    A -->|asks for numbers| T[Six data tools]
    T -->|exact results| A
    A --> V[Verifier<br/>every figure must come<br/>from the question or a tool]
    V -->|ok| R[Answer + steps panel]
    V -->|unsupported figure| A
```

**Tools (the agent can only read numbers through these):** `overall_stats`, `segment_rates`, `score_segment`, `expected_buyers`, `compare_strategies` and `call_profiles` (turns "who should I call?" into plain customer profiles such as *damaged vehicle, not yet insured, aged 28 to 38, premium above 15,100*).

**Guardrails**
- **Verifier:** every number in an answer must appear in the user's question or a tool result (percentages, rounded counts, "x" lifts, "k"/"million" suffixes). An unsupported figure sends the agent back once with the closest real value; if it still fails, the answer carries a visible warning.
- **Limits:** step and time limits, a guard against repeating the same call, result-size cap, retries on overload.
- **Honesty rules:** it says so when a value is not allowed (for example vehicle damage "Maybe"), when asked to forecast (it only has historical data), and asks for the call budget instead of inventing one.
- **Free-tier safety:** requests are spaced to stay under the per-minute limit, 429 errors are retried as Google asks, a used-up daily quota stops cleanly, and the app caps questions per visit and per day.
- **Secrets:** API keys live only in Streamlit secrets or environment variables, never in the repo, and are never printed.

## Does it work? Evidence

### 1. The strategy backtest (no AI involved)

Measured on **76,222 customers the model never saw**, 95% bootstrap ranges in `backtest_results/report.md`.

| Calls (share of customers) | Model score | Simple rule* | Random | Model lift |
|---|---|---|---|---|
| 1,906 (0.5%) | 49.3% | 25.1% | 12.3% | 4.0x |
| 7,622 (2%) | 43.7% | 25.1% | 12.3% | 3.6x |
| 19,055 (5%) | 41.4% | 25.1% | 12.3% | 3.4x |
| 38,111 (10%) | 39.0% | 25.1% | 12.3% | 3.2x |
| 76,222 (20%) | 35.1% | 25.1% | 12.3% | 2.9x |

\*Rule: call customers whose vehicle was damaged and who are not yet insured.

Calling the top 20% by model score reaches **57% of all buyers** (the rule reaches 40%, random 20%). The model beats both baselines in **all 24 subgroups** tested (gender, vehicle age, region, channel, age band and more).

![Gains curve](docs/gains_curve.png)

For 5,000 calls, the agent reports: model scoring about **2,305 buyers (46.1%)**, the readable profile about 1,819 (36.4%), the simple rule 1,253 (25.1%), random 613 (12.3%).

### 2. The agent evaluation (26 questions: lookup, planning, honesty, general)

Expected answers are computed from the data at test time, never typed by hand, and a check fails any answer containing a figure the tools did not return.

| Round | Questions x repeats | Passed |
|---|---|---|
| First run | 20 | 17/20 (85%) |
| After fixing prompts, plus 4 held-out questions | 24 | 23/24 |
| Repeated to expose flaky answers | 24 x 3 | 70/72 |
| After hardening the verifier | 24 x 3 | **72/72, 0 unverified figures** |
| After adding "who to call" profiles and plain-language style | 26 x 2 | **49/52 (94%)**, planning 14/14 |

Along the way a bug in my own checker caused a drop to 65/72, which is why the evaluation re-checks the checker too (`test_verifier.py`). In the latest round, two failures were my test being too strict about wording and one was a prompt that let the model suggest a number it was not given; both are fixed, and the fixes are covered by tests but have not yet had a full re-run.

## Known limits (please read)

- **The verifier checks that a figure exists, not that a sentence pairs figures correctly.** In one evaluation answer the agent attached the model's buyer count to the readable profiles by mistake. Every number was real; the sentence was misleading.
- **Readable profiles reach about 36%, the full model about 46%** (5,000 calls). That gap is why the Planner can score an uploaded file with the real model.
- **The backtest uses one 80/20 split and has no dates**, so it shows what works on customers like these, not a forecast. Hit rates assume calling behaves like the original survey.
- **The agent cannot forecast.** It only knows historical data and says so.
- **LLM variance:** repeat runs of the same question differ by a case or two. Free-tier quotas (per minute and per day) can pause the planner and chatbot; the app says so instead of failing silently.
- **Your uploaded file** is scored in memory and is not stored.

## Run it yourself

```bash
pip install -r requirements.txt     # scikit-learn must stay at 1.6.1, the version the model was pickled with
streamlit run app.py                # run from the folder that holds train.csv and the .joblib file; works without any key
python predictor.py --selftest      # check the model any time; every line must say PASS
```

Keep `train.csv` and `final_xgb_isotonic_model.joblib` in the same folder as `app.py`.

For the **chatbot** (optional) add a free Google AI Studio key: create `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your-key"`, or set the `GEMINI_API_KEY` environment variable. On Streamlit Cloud use **Settings, Secrets**. Never commit a key. Without a key the chatbot still answers from built-in text.

### Evaluation and tests

Run these from the folder that holds the app's Python files:

| Command | What it does |
|---|---|
| `python test_tools.py`, `test_agent.py`, `test_verifier.py`, `test_eval.py`, `test_scoring.py`, `test_backtest.py` | Offline tests (no key, no internet). They use a fake model server. |
| `python backtest.py` | The strategy backtest; writes `backtest_results/`. |
| `python run_eval.py --repeat 2 --delay 5 --budget 250` | The agent evaluation against Gemini (about 2 requests per question; `--budget` stops before the free daily quota is spent). |
| `python agent.py "your question"` | Ask the agent from the command line. |

## Files

| File | Role |
|---|---|
| `app.py`, `style.css`, `light.css` | The dashboard and its themes |
| `chatbot.py` | "Ask the data" assistant, with built-in fallback answers and model fail-over |
| `planner.py` | Planner tab: question box, steps panel, upload-and-score |
| `agent.py`, `tools.py`, `verifier.py` | The agent loop, its six tools and the figure checker |
| `scoring.py` | Scores an uploaded customer file with the model |
| `Insurance_model_.ipynb` | Not deployed: the modelling notebook (kept for reference) |
| `predictor.py`, `final_xgb_isotonic_model.joblib` | The trained, calibrated model |
| `train.csv` | The customer data |
| `eval_set.py`, `run_eval.py`, `backtest.py`, `test_*.py` | Evaluation, backtest and tests |

---

Built by Nishaad Mhatre. Feedback and questions are welcome.

---

Built by Nishaad Mhatre. Feedback and questions are welcome.
