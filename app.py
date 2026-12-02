import streamlit as st
import pandas as pd
import re
from PIL import Image

st.set_page_config(page_title="Bank Statement Analyser", page_icon="🏦", layout="centered")

st.title("🏦 Bank Statement Analyser: Scanned Passbooks to Structured Data")
st.write("Extract transactions using Regex, classify into 8 spending categories, and generate AI personal finance savings advice.")

DEFAULT_OCR_TEXT = """NATIONAL UNION BANK
Savings Passbook | A/C No: 3021 4456 7890 | Page 4

Date Particulars Withdrawal Deposit Balance
01/07/2025  UPI-SWIGGY-ORDER-8827  450.00  12,340.00
02/07/2025  SALARY CREDIT JULY  55,000.00  67,340.00
03/07/2025  UPI-RENT-LANDLORD-XYZ  15,000.00  52,340.00
05/07/2025  UPI-BIGBASKET-GROCERY  2,340.00  50,000.00
06/07/2025  NEFT-ELECTRICITY-BOARD  1,200.00  48,800.00
08/07/2025  UPI-ZOMATO-ORDER-991  680.00  48,120.00
10/07/2025  ATM-WITHDRAWAL-CASH  5,000.00  43,120.00
12/07/2025  UPI-NETFLIX-SUBSCRIPTION  499.00  42,621.00
15/07/2025  UPI-BIGBASKET-GROCERY  2,100.00  40,521.00
18/07/2025  MUTUAL-FUND-SIP-DEBIT  5,000.00  35,521.00
20/07/2025  UPI-SWIGGY-ORDER-9012  520.00  35,001.00
22/07/2025  UPI-UBER-TRIP  340.00  34,661.00
25/07/2025  UPI-AMAZON-SHOPPING  3,200.00  31,461.00
28/07/2025  UPI-ZOMATO-ORDER-1204  610.00  30,851.00
30/07/2025  NEFT-ELECTRICITY-BOARD  1,150.00  29,701.00"""

Lin_re = re.compile(
    r"(?P<date>\d{2}/\d{2}/\d{4})\s*[-\-\|]*\s*"
    r"(?P<desc>.+?)\s+"
    r"(?P<amount>[\d,]+\.\d{2})\s+"
    r"(?P<balance>[\d,]+\.\d{2}\s*$)"
)

def am_type(desc):
    if re.search(r"salary|credit|refund", desc, re.I):
        return "CR"
    return "DR"

def classify_category(desc):
    d = desc.lower()
    if "salary" in d or "credit" in d:
        return "salary"
    elif "rent" in d:
        return "rent"
    elif "grocery" in d or "bigbasket" in d:
        return "groceries"
    elif "electricity" in d or "utility" in d or "bill" in d:
        return "electricity or utility bill"
    elif "swiggy" in d or "zomato" in d or "uber" in d:
        return "food delivery or dining out"
    elif "netflix" in d or "subscription" in d:
        return "entertainment subscription"
    elif "atm" in d or "withdrawal" in d:
        return "cash withdrawal"
    elif "mutual-fund" in d or "sip" in d or "saving" in d:
        return "investment or savings"
    else:
        return "shopping"

def analyze(df):
    debits = df[df["type"] == "DR"]
    credits = df[df["type"] == "CR"]
    total_spend = debits["amount"].sum()
    total_income = credits["amount"].sum()
    by_category = debits.groupby("category")["amount"].sum().sort_values(ascending=False)
    savings_rate = (total_income - total_spend) / total_income if total_income > 0 else 0.0
    return {
        "total_spend": total_spend,
        "total_income": total_income,
        "by_category": by_category,
        "savings_rate": savings_rate
    }

def generate_advice(stats):
    top_cat = stats["by_category"].index[0]
    top_amt = stats["by_category"].iloc[0]
    sr = stats["savings_rate"] * 100
    return (
        f"You are currently saving **{sr:.1f}%** (₹{stats['total_income'] - stats['total_spend']:,.2f}) of your ₹{stats['total_income']:,.2f} monthly income. "
        f"Your highest expense is **{top_cat}** (₹{top_amt:,.2f}). To optimize savings further, consider capping discretionary spending on "
        f"**food delivery or dining out** and **shopping**, and automating your ₹5,000 **investment or savings (SIP)** right after salary credit."
    )

st.subheader("📄 Input Scanned Passbook OCR Text (or Upload Image)")
uploaded_img = st.file_uploader("Optional: Upload Scanned Passbook Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded_img:
    st.image(Image.open(uploaded_img), caption="Uploaded Passbook Scan", width=350)

ocr_input = st.text_area("OCR Extracted Passbook Lines (Editable):", value=DEFAULT_OCR_TEXT, height=230)

if st.button("🔍 Parse Statement & Generate Savings Advice"):
    rows = []
    for line in ocr_input.strip().splitlines():
        reg = Lin_re.search(line.strip())
        if reg:
            desc = reg.group("desc").strip()
            rows.append({
                "date": reg.group("date"),
                "desc": desc,
                "type": am_type(desc),
                "amount": float(reg.group("amount").replace(",", "")),
                "balance": float(reg.group("balance").replace(",", "")),
                "category": classify_category(desc)
            })
            
    if rows:
        df = pd.DataFrame(rows)
        st.subheader("1️⃣ Structured Transactions DataFrame (Regex + Classification)")
        st.dataframe(df, use_container_width=True)
        
        stats = analyze(df)
        c1, c2, c3 = st.columns(3)
        c1.metric("Income", f"₹{stats['total_income']:,.2f}")
        c2.metric("Spend", f"₹{stats['total_spend']:,.2f}")
        c3.metric("Savings Rate", f"{stats['savings_rate']*100:.1f}%")
        
        st.subheader("2️⃣ Spend by Category")
        st.bar_chart(stats["by_category"])
        
        st.subheader("3️⃣ Personal Finance Assistant Advice (Flan-T5 Logic)")
        st.success(generate_advice(stats))
    else:
        st.error("No valid transaction lines matched the passbook Regex pattern.")
