
import streamlit as st
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="KOL Atlas Explorer",
    page_icon="🔬",
    layout="wide"
)

# ── Load data ─────────────────────────────────────────────────
@st.cache_data
def load_data():
    with open("kols_structured.json", "r") as f:
        kols = json.load(f)
    with open("influence_scores.json", "r") as f:
        influence = json.load(f)
    sim_df = pd.read_csv("similarity_matrix.csv", index_col=0)
    return kols, influence, sim_df

kols, influence, sim_df = load_data()

# ── Header ────────────────────────────────────────────────────
st.title("🔬 KOL Atlas Explorer")
st.markdown("A simple tool to explore Key Opinion Leaders in Oncology — their profiles, influence, and research similarity.")
st.divider()

# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["👤 KOL Profiles", "🏆 Influence Rankings", "🔗 Similarity Matrix"])

# ─────────────────────────────────────────────────────────────
# TAB 1 — KOL Profiles
# ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("KOL Profiles")
    st.markdown("Select a KOL to view their structured profile and data confidence scores.")

    kol_names = [k["name"] for k in kols]
    selected = st.selectbox("Select a KOL", kol_names)

    kol = next(k for k in kols if k["name"] == selected)

    col1, col2, col3 = st.columns(3)
    col1.metric("h-index", kol["h_index"]["value"])
    col2.metric("Citations", f"{kol['citation_count']['value']:,}")
    col3.metric("Publications", f"{kol['publication_count']['value']:,}")

    st.markdown("#### Affiliation")
    st.write(f"{kol['affiliation']['value']} *(confidence: {kol['affiliation']['confidence']})*")

    st.markdown("#### Research Areas")
    for area in kol["research_areas"]["value"]:
        st.markdown(f"- {area}")

    st.markdown("#### Data Confidence Scores")
    conf_data = {
        "Field": ["h-index", "Citations", "Publications", "Affiliation", "Research Areas"],
        "Confidence": [
            kol["h_index"]["confidence"],
            kol["citation_count"]["confidence"],
            kol["publication_count"]["confidence"],
            kol["affiliation"]["confidence"],
            kol["research_areas"]["confidence"]
        ]
    }
    st.dataframe(pd.DataFrame(conf_data), hide_index=True, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# TAB 2 — Influence Rankings
# ─────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Influence Score Rankings")
    st.markdown("KOLs ranked by a weighted formula: h-index (40%), citations (30%), publications (20%), recent activity (10%).")

    names  = [k["name"] for k in influence]
    scores = [k["influence_score"] for k in influence]
    colors = ["#2c7bb6", "#74add1", "#abd9e9"]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names[::-1], scores[::-1], color=colors, height=0.5)
    for bar, score in zip(bars, scores[::-1]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"{score:.3f}", va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Influence Score (0-1)", fontsize=11)
    ax.set_title("KOL Influence Score Rankings", fontsize=13, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("#### Detailed Breakdown")
    df = pd.DataFrame(influence)[["rank", "name", "h_index", "citation_count", "publication_count", "recent_activity", "influence_score"]]
    df.columns = ["Rank", "Name", "h-index", "Citations", "Publications", "Recent Activity", "Influence Score"]
    st.dataframe(df, hide_index=True, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# TAB 3 — Similarity Matrix
# ─────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Research Similarity Matrix")
    st.markdown("Cosine similarity between KOL research profiles based on sentence embeddings. Higher = more similar research focus.")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        sim_df,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0.5, vmax=1.0,
        linewidths=0.5,
        linecolor="white",
        ax=ax
    )
    ax.set_title("KOL Research Similarity Matrix", fontsize=13, pad=12)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("#### Key Insight")
    st.info("Slamon and Winer are most similar (0.789) — both focused broadly on breast cancer treatment. Baselga is more distinct due to his PI3K/mTOR focus.")
