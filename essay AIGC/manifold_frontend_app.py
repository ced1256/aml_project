import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import umap

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors


BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "final_processed_data_with_umap_and_transduction.csv"
EMBED_NPY = BASE_DIR / "text_embeddings.npy"


st.set_page_config(
    page_title="AIGC Manifold Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
.main {
  background: radial-gradient(circle at 10% 10%, #fef3c7 0%, #f0f9ff 45%, #e0f2fe 100%);
}
.block-container {
  padding-top: 1.3rem;
}
.glass {
  background: rgba(255,255,255,0.72);
  border: 1px solid rgba(0,0,0,0.08);
  box-shadow: 0 10px 30px rgba(0,0,0,0.08);
  border-radius: 16px;
  padding: 18px;
}
.title {
  font-size: 2rem;
  font-weight: 800;
  margin-bottom: 0.4rem;
  color: #0f172a;
}
.subtitle {
  color: #334155;
  margin-bottom: 0.8rem;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=True)
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner=True)
def load_data():
    if not DATA_CSV.exists() or not EMBED_NPY.exists():
        raise FileNotFoundError(
            "Required artifacts missing. Run notebook to generate final_processed_data_with_umap_and_transduction.csv and text_embeddings.npy"
        )

    df = pd.read_csv(DATA_CSV)
    emb = np.load(EMBED_NPY)

    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )
    reducer.fit(emb)

    known = df[df["generated"].isin([0, 1])].copy()
    known_emb = emb[known.index.to_numpy()]
    known_labels = known["generated"].to_numpy()

    knn = NearestNeighbors(n_neighbors=35, metric="cosine")
    knn.fit(known_emb)

    return df, emb, reducer, knn, known_labels, known.index.to_numpy()


def infer_ai_probability(query_emb, knn, known_labels):
    dists, idx = knn.kneighbors(query_emb.reshape(1, -1), return_distance=True)
    neigh_labels = known_labels[idx[0]]

    # distance-weighted AI probability
    w = 1.0 / (dists[0] + 1e-6)
    ai_prob = float((w * (neigh_labels == 1)).sum() / w.sum())
    return ai_prob, neigh_labels, dists[0]


def plot_3d_with_query(df, query_coord=None):
    human = df[df["generated"] == 0]
    ai = df[df["generated"] == 1]
    novel = df[df["generated"] == -1]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=human["umap_x"], y=human["umap_y"], z=human["umap_z"],
            mode="markers",
            marker=dict(size=3.5, color="#3b82f6", opacity=0.55),
            name="Human (0)",
            hovertemplate="Human<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=ai["umap_x"], y=ai["umap_y"], z=ai["umap_z"],
            mode="markers",
            marker=dict(size=3.5, color="#ef4444", opacity=0.55),
            name="AI baseline (1)",
            hovertemplate="AI baseline<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=novel["umap_x"], y=novel["umap_y"], z=novel["umap_z"],
            mode="markers",
            marker=dict(size=7, color="#facc15", line=dict(color="#111827", width=1.2), opacity=0.95),
            name="Novel AI (-1)",
            hovertemplate="Novel set<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
        )
    )

    if query_coord is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[query_coord[0]], y=[query_coord[1]], z=[query_coord[2]],
                mode="markers",
                marker=dict(size=13, color="#10b981", symbol="diamond", line=dict(color="#052e16", width=2.0)),
                name="Your Essay",
                hovertemplate="Your essay<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_white",
        title="3D UMAP Manifold",
        legend=dict(orientation="h", y=1.04, x=0),
        margin=dict(l=0, r=0, t=45, b=0),
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
            bgcolor="rgba(0,0,0,0)",
        ),
        height=670,
    )
    return fig


def plot_2d_manifold(df, query_coord=None):
    fig = go.Figure()

    for label, color, name in [
        (0, "#3b82f6", "Human (0)"),
        (1, "#ef4444", "AI baseline (1)"),
        (-1, "#facc15", "Novel AI (-1)"),
    ]:
        sub = df[df["generated"] == label]
        fig.add_trace(
            go.Scatter(
                x=sub["umap_x"], y=sub["umap_y"],
                mode="markers",
                marker=dict(size=6 if label == -1 else 4, color=color, opacity=0.75),
                name=name,
            )
        )

    if query_coord is not None:
        fig.add_trace(
            go.Scatter(
                x=[query_coord[0]], y=[query_coord[1]],
                mode="markers",
                marker=dict(size=15, color="#10b981", symbol="diamond", line=dict(color="#14532d", width=2)),
                name="Your Essay",
            )
        )

    fig.update_layout(
        template="plotly_white",
        title="Manifold Top-Down (UMAP-1 vs UMAP-2)",
        margin=dict(l=0, r=0, t=45, b=0),
        height=340,
        xaxis_title="UMAP-1",
        yaxis_title="UMAP-2",
        legend=dict(orientation="h", y=1.05, x=0),
    )
    return fig


def main():
    st.markdown('<div class="title">AIGC Manifold Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Paste an essay on the left. The right panel maps it onto the learned manifold in real time.</div>',
        unsafe_allow_html=True,
    )

    df, _, reducer, knn, known_labels, _ = load_data()
    model = load_model()

    left, right = st.columns([1, 1.65], gap="large")

    query_coord = None
    ai_prob = None

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        essay = st.text_area(
            "Essay Input",
            height=430,
            placeholder="Paste the essay text here...",
            label_visibility="visible",
        )

        analyze = st.button("Map Essay On Manifold", type="primary", use_container_width=True)

        if analyze and essay.strip():
            with st.spinner("Embedding and projecting your essay..."):
                query_emb = model.encode([essay.strip()])[0]
                query_coord = reducer.transform(np.array([query_emb]))[0]
                ai_prob, neigh_labels, dists = infer_ai_probability(query_emb, knn, known_labels)

            st.success("Essay mapped successfully.")
            st.metric("Estimated AI Probability", f"{ai_prob * 100:.1f}%")
            st.caption(
                f"Nearest-neighbor summary: AI neighbors = {(neigh_labels == 1).sum()}/{len(neigh_labels)} | "
                f"Mean cosine distance = {float(np.mean(dists)):.4f}"
            )

        elif analyze:
            st.warning("Please enter an essay first.")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        fig3d = plot_3d_with_query(df, query_coord=query_coord)
        st.plotly_chart(fig3d, use_container_width=True, config={"displaylogo": False})

        fig2d = plot_2d_manifold(df, query_coord=query_coord)
        st.plotly_chart(fig2d, use_container_width=True, config={"displaylogo": False})

        st.caption(
            "Inference in this app is nearest-neighbor based on embedding space for fast interaction; "
            "your notebook remains the canonical transductive experiment."
        )


if __name__ == "__main__":
    main()
