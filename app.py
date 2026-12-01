import streamlit as st
from transformers import pipeline

@st.cache_resource          # load the model once, not on every click
def load_model():
    return pipeline("text-classification",
                    model="nisarga166/signal-desk-distilbert", top_k=3)

clf = load_model()

st.title("Signal Desk")
headline = st.text_input("News headline")

if headline:
    for r in clf([headline])[0]:
        st.write(f"**{r['label']}**: {r['score']*100:.1f}%")
        st.progress(r["score"])
