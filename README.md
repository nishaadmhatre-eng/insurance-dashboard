# Cross-Sell Insights: vehicle-insurance dashboard

An interactive dashboard that shows **which health-insurance customers say yes to a vehicle-insurance cross-sell**, and scores any single customer with a calibrated prediction model.

**Live app:** [ADD YOUR STREAMLIT LINK HERE] &nbsp;|&nbsp; **Built with:** Python, Streamlit, Plotly, XGBoost, scikit-learn, Gemini (free tier, chatbot only)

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
| **Predict Purchase** | Describe one customer (9 inputs) and get a calibrated probability of buying, and whether it is above the model's calling threshold. |
| **Ask the data** (chat button) | A chatbot that explains the dashboard, answers from the data and can set filters for you. Works without an AI key too, using built-in answers. |

Light and dark themes (dark by default), animations, a collapsible sidebar, mobile friendly.

## Deployment

- The app is deployed on **Streamlit Community Cloud** from this GitHub repository (`main` branch), which redeploys automatically on every push.
- The trained model is loaded from the `.joblib` file; `scikit-learn` is pinned to 1.6.1 in `requirements.txt` because the model was saved with that version.
- The chatbot key is stored in **Settings, Secrets** on Streamlit Cloud, never in the repo. The chatbot is rate-limited per visit and per day to stay inside the free tier, and falls back to built-in answers when the AI is unavailable.

## Run it yourself

```bash
pip install -r requirements.txt     # scikit-learn must stay at 1.6.1, the version the model was pickled with
streamlit run app.py                # run from the folder that holds train.csv and the .joblib file
python predictor.py --selftest      # check the model any time; every line must say PASS
```

Keep `train.csv` and `final_xgb_isotonic_model.joblib` in the same folder as `app.py`.

For the **chatbot** (optional) add a free Google AI Studio key: create `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your-key"`, or set the `GEMINI_API_KEY` environment variable. On Streamlit Cloud use **Settings, Secrets**. Never commit a key. Without a key the chatbot still answers from built-in text.

## Files

| File | Role |
|---|---|
| `app.py`, `style.css`, `light.css` | The dashboard and its two themes |
| `chatbot.py` | "Ask the data" assistant, with built-in fallback answers and model fail-over |
| `predictor.py`, `final_xgb_isotonic_model.joblib` | The trained, calibrated model and its loader (`--selftest`) |
| `train.csv` | The customer data |
| `requirements.txt` | Python packages |

## Limits

- The model learns from one survey-style dataset with one 80/20 split and no dates, so it describes customers like these; it is not a forecast.
- A probability is an average over similar customers, not a promise about one person.
- The free-tier chatbot can pause when Google quotas run out; the app says so and shows a built-in answer.

---

Built by Nishaad Mhatre. Feedback and questions are welcome.
