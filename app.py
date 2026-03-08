
import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
import joblib
from datetime import date

import os

DB_FOLDER = "database"
os.makedirs(DB_FOLDER, exist_ok=True)

DB_PATH = os.path.join(DB_FOLDER, "expenses.db")

def get_connection():
    return sqlite3.connect(DB_PATH)

def create_table():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS expenses(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        amount REAL,
        category TEXT,
        description TEXT
        )
    """)
    conn.commit()
    conn.close()

def insert_expense(date, amount, category, description):
    conn = get_connection()
    c = conn.cursor()
    c.execute("INSERT INTO expenses(date,amount,category,description) VALUES (?,?,?,?)",
              (date, amount, category, description))
    conn.commit()
    conn.close()

def fetch_expenses():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM expenses", conn)
    conn.close()
    return df

create_table()

st.set_page_config(page_title="AI Expense Dashboard", layout="wide")
st.title("💰 AI Expense Prediction & Financial Analytics System")

menu = st.sidebar.selectbox(
    "Navigation",
    ["Dashboard","Add Expense","Expense History","Analytics","Prediction"]
)

if menu == "Add Expense":
    st.subheader("Add New Expense")

    col1,col2 = st.columns(2)

    with col1:
        expense_date = st.date_input("Date", date.today())
        amount = st.number_input("Amount",0.0)

    with col2:
        category = st.selectbox("Category",
        ["Food","Transport","Shopping","Bills","Entertainment","Health"])
        description = st.text_input("Description")

    if st.button("Add Expense"):
        insert_expense(str(expense_date),amount,category,description)
        st.success("Expense Added Successfully")

elif menu == "Expense History":
    st.subheader("All Expenses")
    df = fetch_expenses()
    st.dataframe(df)

elif menu == "Dashboard":
    df = fetch_expenses()

    if len(df) == 0:
        st.info("No expenses added yet")
    else:
        total = df["amount"].sum()
        avg = df["amount"].mean()

        col1,col2 = st.columns(2)
        col1.metric("Total Spending", f"₹ {total:.2f}")
        col2.metric("Average Expense", f"₹ {avg:.2f}")

elif menu == "Analytics":

    df = fetch_expenses()

    if len(df)==0:
        st.warning("Add expenses first")
    else:

        df["date"] = pd.to_datetime(df["date"])

        st.subheader("Category Spending")
        fig = px.pie(df, names="category", values="amount")
        st.plotly_chart(fig,use_container_width=True)

        st.subheader("Expense Trend")
        fig2 = px.line(df, x="date", y="amount")
        st.plotly_chart(fig2,use_container_width=True)

elif menu == "Prediction":

    st.subheader("Next Month Expense Prediction")

    try:
        model = joblib.load("models/expense_model.pkl")
        df = fetch_expenses()

        if len(df) == 0:
            st.warning("Add expenses first")

        else:
            df["date"] = pd.to_datetime(df["date"])
            df["month"] = df["date"].dt.month

            # get last month from data
            last_month = df["month"].max()

            # next month
            next_month = last_month + 1

            pred = model.predict([[next_month]])

            st.metric("Predicted Next Month Expense", f"₹ {pred[0]:.2f}")

    except Exception as e:
        st.error("Train model first using train_model.py")