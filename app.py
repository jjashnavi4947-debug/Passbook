import streamlit as st
import pandas as pd
import numpy as np
import easyocr
import re
from PIL import Image

st.set_page_config(page_title="Bank Statement Analyser", page_icon="🏦", layout="centered")

st.title("🏦 Bank Statement Analyser: Scanned Passbooks to Structured Data")
st.write("Upload any scanned bank passbook image (JPG/PNG) to extract real transactions via OCR + Regex and generate monthly spending summaries.")

@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"], gpu=False)

reader = load_ocr()

def classify_category(desc, t_type):
    if t_type == "CR":
        return "salary"
    d = desc.lower()
    if "rent" in d:
        return "rent"
    elif any(k in d for k in ["grocery", "bigbasket", "mart", "super"]):
        return "groceries"
    elif any(k in d for k in ["electricity", "utility", "bill", "water", "gas"]):
        return "electricity or utility bill"
    elif any(k in d for k in ["swiggy", "zomato", "uber", "food", "restaurant"]):
        return "food delivery or dining out"
    elif any(k in d for k in ["netflix", "subscription", "prime"]):
        return "entertainment subscription"
    elif any(k in d for k in ["atm", "withdrawal", "cash", "wdl"]):
        return "cash withdrawal"
    elif any(k in d for k in ["mutual", "sip", "saving", "rd", "fd"]):
        return "investment or savings"
    else:
        return "shopping"

def am_type(line):
    if re.search(r"salary|credit|dep|by |\bcr\b", line, re.I):
        return "CR"
    return "DR"

uploaded_img = st.file_uploader("Upload Scanned Passbook Transaction Page (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_img is not None:
    image = Image.open(uploaded_img).convert("RGB")
    st.image(image, caption="Uploaded Passbook Scan", width=400)
    
    if st.button("🔍 Extract Real Text & Analyse Spending"):
        with st.spinner("Reading text from your image using EasyOCR..."):
            ocr_lines = reader.readtext(np.array(image), detail=0, paragraph=True)
            
            with st.expander("📄 Raw OCR Text Extracted from Your Image"):
                for l in ocr_lines:
                    st.text(l)
                    
            rows = []
            date_re = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
            num_re = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d{2})\b")
            
            for line in ocr_lines:
                d_match = date_re.search(line)
                nums = num_re.findall(line)
                if d_match and nums:
                    dt = d_match.group(0)
                    vals = [float(n.replace(",", "")) for n in nums]
                    amt = vals[0]
                    bal = vals[-1] if len(vals) > 1 else amt
                    desc = re.sub(date_re, "", line)
                    for n in nums:
                        desc = desc.replace(n, "")
                    desc = desc.strip(" |-:/") or "Bank Entry"
                    t_type = am_type(line)
                    rows.append({
                        "date": dt,
                        "desc": desc[:45],
                        "type": t_type,
                        "amount": amt,
                        "balance": bal,
                        "category": classify_category(desc, t_type)
                    })
                    
            if rows:
                df = pd.DataFrame(rows)
                st.subheader("1️⃣ Extracted Transactions Table (From Your Image)")
                st.dataframe(df, use_container_width=True)
                
                inc = df[df["type"] == "CR"]["amount"].sum()
                spd = df[df["type"] == "DR"]["amount"].sum()
                c1, c2, c3 = st.columns(3)
                c1.metric("Income", f"₹{inc:,.2f}")
                c2.metric("Spend", f"₹{spd:,.2f}")
                c3.metric("Net Flow", f"₹{(inc - spd):,.2f}")
                
                if spd > 0:
                    st.subheader("2️⃣ Spend by Category")
                    st.bar_chart(df[df["type"] == "DR"].groupby("category")["amount"].sum())
            else:
                st.warning("No date + amount rows found in this image. Please upload a clear bank statement page containing transaction dates and amounts (e.g., 01/07/2025 ... 500.00).")
