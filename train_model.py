import pandas as pd
from sklearn.linear_model import LinearRegression
import sqlite3
import joblib
import os

os.makedirs("models", exist_ok=True)

conn = sqlite3.connect("database/expenses.db")

df = pd.read_sql_query("SELECT * FROM expenses", conn)

if len(df) == 0:
    print("Add expenses first")
    exit()

df["date"] = pd.to_datetime(df["date"])

# create month column
df["month"] = df["date"].dt.month

# group by month and sum expenses
monthly_expense = df.groupby("month")["amount"].sum().reset_index()

X = monthly_expense[["month"]]
y = monthly_expense["amount"]

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "models/expense_model.pkl")

print("Model trained successfully")