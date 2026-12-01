import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Human-AI Conversation Corpus", page_icon="💬", layout="wide")
DATA_PATH = Path(__file__).parent / "data" / "synthetic_conversation_corpus.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("💬 Human-AI Conversation Corpus")
st.caption("A small NLP project for corpus exploration and transparent synthetic annotation")

with st.sidebar:
    st.header("Explore corpus")
    topics = ["All"] + sorted(df["topic_label"].dropna().unique().tolist())
    selected_topic = st.selectbox("Topic", topics)
    intents = ["All"] + sorted(df["intent_label"].dropna().unique().tolist())
    selected_intent = st.selectbox("Intent", intents)
    search = st.text_input("Search conversation text")

filtered = df.copy()
if selected_topic != "All":
    filtered = filtered[filtered["topic_label"] == selected_topic]
if selected_intent != "All":
    filtered = filtered[filtered["intent_label"] == selected_intent]
if search.strip():
    filtered = filtered[filtered["text"].str.contains(search, case=False, na=False)]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Corpus records", f"{len(df):,}")
c2.metric("Filtered records", f"{len(filtered):,}")
c3.metric("Topics", df["topic_label"].nunique())
c4.metric("Intent categories", df["intent_label"].nunique())

tab1, tab2, tab3 = st.tabs(["Corpus explorer", "Annotation analytics", "About & limitations"])

with tab1:
    st.subheader("Conversation records")
    display_cols = ["conversation_id", "text", "paired_ai_response", "topic_label",
                    "intent_label", "sentiment_label", "dialogue_act_label"]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_conversation_corpus.csv", mime="text/csv")

with tab2:
    st.subheader("Synthetic annotation distribution")
    left, right = st.columns(2)
    with left:
        fig = px.histogram(df, x="topic_label", color="topic_label",
                           title="Records by topic")
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.histogram(df, x="intent_label", color="intent_label",
                            title="Records by intent")
        st.plotly_chart(fig2, use_container_width=True)
    with right:
        fig3 = px.histogram(df, x="sentiment_label", color="sentiment_label",
                            title="Records by sentiment")
        st.plotly_chart(fig3, use_container_width=True)
        fig4 = px.histogram(df, x="dialogue_act_label", color="dialogue_act_label",
                            title="Records by dialogue act")
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Text length overview")
    st.write(df["word_count"].describe().to_frame("word_count"))

with tab3:
    st.subheader("Project overview")
    st.write("""
    This prototype demonstrates a structured conversational corpus and a transparent,
    rule-based synthetic annotation pipeline. Each row represents a synthetic human prompt
    paired with an AI-style response. Labels include topic, intent, sentiment and dialogue act.
    """)
    st.warning("""
    **Important limitation:** The examples are template-generated synthetic data, not real
    user conversations. Labels are heuristic weak labels, not expert-validated ground truth.
    The dashboard demonstrates corpus organization and exploratory analysis; it does not
    establish model accuracy or human-level annotation quality.
    """)
    st.markdown("**Annotation method:** inspectable keyword and punctuation heuristics.")
    st.markdown("**Suggested next improvement:** manually review a sample and report agreement or error patterns.")

st.divider()
st.caption("Academic prototype • Synthetic data • Transparent heuristic annotation")
