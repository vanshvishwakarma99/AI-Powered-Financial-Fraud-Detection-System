import pandas as pd
import streamlit as st

from screener.data import CATEGORIES
from screener.features import FEATURES, build_features
from screener.predict import load, score

st.set_page_config(page_title="AI-Powered Financial Fraud Detection System", page_icon="🔍")


st.title("🔍 AI-Powered Financial Fraud Detection System")
st.caption("Demo model trained on synthetic data. Do not use it for real decisions.")

left, right = st.columns(2)
amount = left.number_input("Transaction amount (₹)", min_value=1.0, value=700.0, step=100.0)
average = right.number_input("Customer's past average (₹)", min_value=1.0, value=700.0, step=100.0)
category = left.selectbox("Category", CATEGORIES)
hour = right.slider("Hour of day", 0, 23, 14)
prior = left.number_input("Past transactions", min_value=0, value=40)
recent = right.number_input("Transactions in last 24 hours", min_value=0, value=0)
foreign = left.checkbox("Foreign transaction")
device = right.checkbox("New device")

if st.button("Check transaction", type="primary"):
    result = score({
        "amount": amount, "hour": hour, "is_foreign": int(foreign),
        "new_device": int(device), "prior_txns": prior,
        "amount_ratio": amount / average, "txns_24h": recent, "category": category,
    })

    if result["decision"] == "BLOCK":
        st.error("BLOCK: both models flagged this transaction.")
    elif result["decision"] == "REVIEW":
        st.warning("REVIEW: one model flagged this transaction.")
    else:
        st.success("APPROVE: neither model flagged this transaction.")

    a, b = st.columns(2)
    a.metric("Classifier fraud score", f"{result['fraud_score']:.1%}")
    b.metric("Anomaly score", f"{result['anomaly_score']:.3f}", help="Higher means more unusual")

    scaler, model = load()
    row = pd.DataFrame([{
        "amount": amount, "hour": hour, "is_foreign": int(foreign),
        "new_device": int(device), "prior_txns": prior,
        "amount_ratio": amount / average, "txns_24h": recent, "category": category,
    }])
    clf = model["classifier"]
    if hasattr(clf, "coef_"):
        impact = pd.Series(
            scaler.transform(row[FEATURES])[0] * clf.coef_[0],
            index=[n.split("__")[1] for n in scaler.get_feature_names_out()])
        st.write("**What pushed the score up**")
        top = impact[impact > 0].sort_values(ascending=False).head(3)
        if top.empty:
            st.write("No factor raised the score.")
        else:
            st.bar_chart(top)

    st.session_state.setdefault("history", []).append(
        {"amount": amount, "category": category, "hour": hour, **result})

if st.session_state.get("history"):
    st.subheader("Checked this session")
    past = pd.DataFrame(st.session_state["history"])
    st.dataframe(past, hide_index=True)
    st.download_button("Download history", past.to_csv(index=False), "history.csv")
    if st.button("Clear history"):
        del st.session_state["history"]
        st.rerun()

st.divider()
st.subheader("Check many transactions")
file = st.file_uploader("Upload a CSV with the same columns as the dataset", type="csv")

if file:
    raw = pd.read_csv(file)
    needed = {"txn_id", "customer_id", "ts", "amount", "category", "is_foreign", "new_device"}
    missing = needed - set(raw.columns)
    if missing:
        st.error(f"Missing columns: {', '.join(sorted(missing))}")
    else:
        labelled = "is_fraud" in raw.columns
        if not labelled:
            raw["is_fraud"] = 0
        data = build_features(raw)
        scaler, model = load()
        x = scaler.transform(data[FEATURES])
        data["fraud_score"] = model["classifier"].predict_proba(x)[:, 1]
        flagged = data["fraud_score"] >= model["clf_threshold"]
        unusual = -model["anomaly"].score_samples(x) >= model["anomaly_threshold"]
        data["decision"] = "APPROVE"
        data.loc[flagged | unusual, "decision"] = "REVIEW"
        data.loc[flagged & unusual, "decision"] = "BLOCK"

        counts = data["decision"].value_counts()
        cols = st.columns(4)
        cols[0].metric("Transactions", len(data))
        cols[1].metric("Approve", int(counts.get("APPROVE", 0)))
        cols[2].metric("Review", int(counts.get("REVIEW", 0)))
        cols[3].metric("Block", int(counts.get("BLOCK", 0)))
        risky = data[data["decision"] != "APPROVE"]
        st.metric("Amount under review or blocked", f"₹{risky['amount'].sum():,.0f}")

        if labelled:
            fraud = int(data["is_fraud"].sum())
            found = int(risky["is_fraud"].sum())
            st.info(f"Labels found: {found} of {fraud} fraud cases were flagged, "
                    f"along with {len(risky) - found} genuine transactions.")

        st.bar_chart(counts)
        st.write("**Flagged amount by category**")
        st.bar_chart(risky.groupby("category")["amount"].sum())

        choice = st.multiselect("Show decisions", ["BLOCK", "REVIEW"], default=["BLOCK", "REVIEW"])
        result = risky[risky["decision"].isin(choice)].sort_values("fraud_score", ascending=False)
        result = result[["txn_id", "customer_id", "ts", "amount", "category", "fraud_score", "decision"]]
        st.dataframe(result, hide_index=True)
        st.download_button("Download flagged transactions", result.to_csv(index=False), "flagged.csv")
