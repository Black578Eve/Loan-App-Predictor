import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans

st.title("💰 Loan Approval Predictor")
st.caption("Will the bank approve your loan? I checked the data.")

data = [
    ["Ada", 450000, 1000000, 780, "Own"],
    ["Bola", 180000, 2000000, 520, "Rent"],
    ["Chidi", 700000, 1500000, 810, "Own"],
    ["Damilola", 120000, 800000, 480, "Rent"],
    ["Emeka", 350000, 1200000, 690, "Mortgage"],
    ["Fatima", 900000, 3000000, 760, "Own"],
    ["Grace", 250000, 2500000, 540, "Rent"],
    ["Hassan", 550000, 900000, 720, "Mortgage"],
    ["Ife", 150000, 500000, 610, "Rent"],
    ["John", 800000, 4000000, 580, "Mortgage"],
    ["Kemi", 400000, 700000, 800, "Own"],
    ["Ladi", 200000, 1800000, 500, "Rent"],
]

df = pd.DataFrame(data, columns=["Name", "Income", "Loan", "CreditScore", "Housing"])

model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(df[["Income", "Loan", "CreditScore"]])

order = df.groupby("Cluster")["CreditScore"].mean().sort_values().index
names = {order[0]: "High Risk", order[1]: "Medium Risk", order[2]: "Low Risk"}
df["Risk"] = df["Cluster"].map(names)

housing = st.radio(
    "Housing Status",
    ["All", "Rent", "Own", "Mortgage"],
    horizontal=True,
    help="Filter applicants by where they live"
)

filtered = df if housing == "All" else df[df["Housing"] == housing]

st.subheader("Credit Score Waves")
fig = px.histogram(
    filtered, x="CreditScore", color="Risk",
    barmode="overlay", opacity=0.65, nbins=10,
    title="Credit Score: High Risk vs Low Risk"
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Income vs Loan Amount")
fig2 = px.scatter(filtered, x="Income", y="Loan", color="Risk",
                  hover_name="Name", hover_data=["CreditScore", "Housing"])
st.plotly_chart(fig2, use_container_width=True)

st.subheader("🎚️ Test Your Own Loan")
income = st.slider("Monthly Income (₦)", 50000, 1000000, 300000, 10000,
                   help="Your total monthly income")
loan = st.slider("Loan Amount (₦)", 100000, 5000000, 1000000, 50000,
                 help="How much you want to borrow")
credit = st.slider("Credit Score", 300, 850, 650,
                   help="Higher score means you repay well")

your_housing = st.radio("Your Housing Status", ["Rent", "Own", "Mortgage"],
                        horizontal=True)

if st.button("♨️Check My Risk"):
    cluster = model.predict([[income, loan, credit]])[0]
    st.success(f"Your risk group: **{names[cluster]}** ({your_housing})")

st.subheader("All Applicants")
st.dataframe(filtered, use_container_width=True)