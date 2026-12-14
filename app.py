"""app.py - our final project website: Heart disease - how many mistakes can we accept?

Run it on your computer with:   streamlit run app.py
The six sections are the six parts of our 10-minute presentation - from top to bottom.
"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.metrics import roc_auc_score

from tools import (CATEGORICAL, LABELS, NUMERIC, TARGET, choose_threshold, cleaning_summary, load_data, make_features, read_raw,
                   split, threshold_report, train_models)

warnings.filterwarnings("ignore", category=UserWarning)        # sklearn: "X has feature names" on one-row inputs
st.set_page_config(page_title="Heart disease - how many mistakes can we accept?", page_icon="🫀", layout="wide")
HERE = Path(__file__).resolve().parent
COLORS = {"no": "#4C9F70", "yes": "#C8553D"}                      # healthy = green, sick = red - the same on every chart
BEST = "Logistic regression (GridSearchCV)"
MIN_RECALL = 0.9                                                 # our rule: find at least 9 of 10 sick patients


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # train the models ONCE (classes 9+10)
def get_models(data):
    X_train, X_test, y_train, y_test = split(data)
    models = train_models(X_train, y_train)
    threshold = choose_threshold(models[BEST].best_estimator_, X_train, y_train, min_recall=MIN_RECALL)
    return models, threshold, X_train, X_test, y_train, y_test


data = get_data()
models, our_threshold, X_train, X_test, y_train, y_test = get_models(data)
best = models[BEST]
p_test = best.predict_proba(X_test)[:, 1]

st.title("🫀 Heart disease: how many mistakes can we accept?")
st.caption("Final project · Introduction to Python and Machine Learning · Kozminski University · Team: Maksym, Szymon, Maciej")
st.warning("This is a school project, **not medical advice**. Do not use it to decide anything about your health.")
st.video(str(HERE / "assets" / "intro.mp4"))                        # our 27-second intro (made in code with Remotion)

# ---------------------------------------------------------------- 1. the question
st.header("1️⃣ Our question")
st.markdown(f"""
A model helps doctors decide whether a patient has heart disease. **Which mistakes does it make, and where should we set
the threshold?**

The two mistakes are not equally bad:
- 🔴 **a missed sick patient** (*false negative*): they go home without treatment;
- 🟡 **an unnecessary further test** (*false positive*): it costs time and money, but harms nobody.

**Our hypothesis** (in the [README](https://github.com/FryFand/alk-final-heart-disease/blob/main/README.md), written on
13.12.2026 before we looked at the data): sick patients have a lower maximum heart rate and more ST depression; a logistic
regression is right for 80–85% of the patients; SVM and an MLP are not clearly better; to miss fewer than 1 in 10 sick
patients we must lower the threshold to about 0.3.
""")

# ---------------------------------------------------------------- 2. the data
st.header("2️⃣ Our data")
raw = read_raw()
cleaning = cleaning_summary()
st.markdown(f"""
**Source:** the *Heart Disease (Cleveland)* dataset, UCI Machine Learning Repository: the file `processed.cleveland.data`
with **{len(raw)} patients** of the Cleveland Clinic (1988) and its description file `heart-disease.names`.
This is what the raw file looks like: **no column names**, **`?`** for a missing value, **numbers** for categories.
""")
st.dataframe(raw[raw.eq("?").any(axis=1)], hide_index=True)
st.markdown(f"""
**What `load_data()` in `tools.py` does:**
1. adds the 14 column names from the description file;
2. reads `?` as a missing value: **{cleaning["missing_ca"]} patients have no `ca`, {cleaning["missing_thal"]} have no `thal`**.
   We remove incomplete rows instead of inventing values;
3. checks impossible values (blood pressure, cholesterol, heart rate > 0; age 18–100): there are none;
4. turns the numbers into readable categories, e.g. chest pain `4` → *asymptomatic*, `thal` `7` → *reversible defect*;
5. makes the target: `num` 0 = **no** disease, 1–4 = **yes** (the file has 4 levels of severity; we only ask yes/no).

**Result: {len(data)} patients, {(data[TARGET] == 'yes').sum()} sick ({(data[TARGET] == 'yes').mean():.0%})** – a balanced
data set. The clean table is also saved as `data/heart_clean.csv`.
""")
st.subheader("Data cleaning summary")
cleaning_table = pd.DataFrame({
    "Step": ["Original data", "Removed rows", "Clean data"],
    "Patients": [cleaning["original"], cleaning["removed"], cleaning["clean"]],
})
st.dataframe(cleaning_table, hide_index=True)

with st.expander("The clean table"):
