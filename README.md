1. `pip install -r requirements.txt` (scikit-learn must stay at 1.6.1, the version the model was pickled with).
2. Keep `train.csv` and `final_xgb_isotonic_model.joblib` in this folder, then run `streamlit run app.py` from here.
3. Check the model any time with `python predictor.py --selftest` (all lines must say PASS).
