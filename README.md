# 🏦 Loan Approval Predictor

Will the bank approve your loan? I built a model to check.

A simple Streamlit app that groups loan applicants into
High Risk, Medium Risk, and Low Risk using KMeans clustering.

## What it does

- Groups 12 loan applicants into 3 risk groups with KMeans
- Filter applicants by Housing Status: Rent, Own, or Mortgage
- Credit Score waves chart: High Risk vs Low Risk
- Income vs Loan Amount scatter chart
- Sliders to test your own loan and see your risk group

## Built with

- Python
- Streamlit
- Pandas
- Plotly
- Scikit-learn (KMeans)

## How it works

1. Applicant data is stored in a Pandas DataFrame
2. KMeans groups applicants by Income, Loan, and Credit Score
3. The group with the lowest credit score is labelled High Risk
4. The group with the highest credit score is labelled Low Risk
5. Your slider values are predicted into the closest group

