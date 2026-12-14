import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

MODEL_PATH = "titanic_logreg.pkl"
FEATURES = ["age", "sibsp", "parch", "fare", "pclass", "sex", "embarked"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Model file '{MODEL_PATH}' not found. Put it in the same folder as app.py.")
    st.stop()

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details in the sidebar to estimate the chance of survival.")

# ---------- Sidebar inputs ----------
st.sidebar.header("Passenger details")

pclass = st.sidebar.selectbox("Passenger class", [1, 2, 3], index=2)
sex = st.sidebar.radio("Sex", ["male", "female"], horizontal=True)

age_known = st.sidebar.checkbox("Age is known", value=True)
age = st.sidebar.slider("Age", 0, 80, 30) if age_known else np.nan

sibsp = st.sidebar.number_input("Siblings / spouses aboard", 0, 8, 0)
parch = st.sidebar.number_input("Parents / children aboard", 0, 6, 0)
fare = st.sidebar.number_input("Fare paid (£)", 0.0, 520.0, 32.0, step=1.0)

embarked_label = st.sidebar.selectbox(
    "Port of embarkation", ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"]
)
embarked = embarked_label[-2]  # extracts S / C / Q

# ---------- Predict ----------
row = pd.DataFrame([{
    "age": age, "sibsp": sibsp, "parch": parch, "fare": fare,
    "pclass": pclass, "sex": sex, "embarked": embarked,
}])[FEATURES]

if st.sidebar.button("Predict", type="primary", use_container_width=True):
    proba = float(model.predict_proba(row)[0, 1])
    survived = proba >= 0.5

    st.subheader("Result")
    if survived:
        st.success(f"Likely to SURVIVE  ({proba:.1%})")
    else:
        st.error(f"Likely to NOT survive  ({proba:.1%} chance of survival)")

    st.progress(proba, text=f"Survival probability: {proba:.1%}")

    col1, col2 = st.columns(2)
    col1.metric("Survival probability", f"{proba:.1%}")
    col2.metric("Death probability", f"{1 - proba:.1%}")

    with st.expander("Input sent to the model"):
        st.dataframe(row, use_container_width=True)

    # Which features pushed the prediction up or down
    try:
        prep = model.named_steps["prep"]
        clf = model.named_steps["clf"]
        names = prep.get_feature_names_out()
        values = prep.transform(row)
        values = values.toarray() if hasattr(values, "toarray") else np.asarray(values)
        contrib = pd.Series(values[0] * clf.coef_[0], index=names).sort_values()
        contrib = contrib[contrib != 0]

        with st.expander("What influenced this prediction?"):
            st.caption("Positive values push toward survival, negative values toward death.")
            st.bar_chart(contrib)
    except Exception:
        pass
else:
    st.info("Set the details on the left, then click **Predict**.")

st.caption("Logistic regression model trained on seaborn's Titanic dataset. For learning purposes only.")
