
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import plotly.express as px
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
F = ROOT / "figures"

st.set_page_config(
    page_title="SHP-LAR | Research Lab",
    page_icon="🕸️",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: #14243b;
}

[data-testid="stSidebar"] * {
    color: #e5edf8;
}

[data-testid="stMetric"] {
    border: 1px solid #64748b44;
    padding: 14px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: clamp(18px, 2vw, 28px);
}

[data-testid="stMetricValue"] > div {
    overflow: visible;
    text-overflow: clip;
    white-space: normal;
    overflow-wrap: anywhere;
}

.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def read_csv(path, stamp):
    return pd.read_csv(
        path,
        dtype={"subreddit": str}
    )


def load(path):

    if not path.exists():
        st.warning(
            f"Missing file: {path.relative_to(ROOT)}"
        )
        return pd.DataFrame()

    try:
        return read_csv(
            str(path),
            path.stat().st_mtime_ns
        )

    except (
        pd.errors.EmptyDataError,
        ValueError,
        OSError
    ) as e:

        st.warning(str(e))
        return pd.DataFrame()


def show_csv(name):

    df = load(R / name)

    if not df.empty:

        st.dataframe(
            df,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download " + name,
            (R / name).read_bytes(),
            name,
            "text/csv",
            key=name
        )

    return df


def charts(df, x, metrics, color=None):

    if df.empty or x not in df:
        return

    for y in metrics:

        if y not in df:
            continue

        fig = px.bar(
            df,
            x=x,
            y=y,
            color=color if color in df else None,
            barmode="group",
            title=y.replace("_", " ").title()
        )

        fig.update_layout(
            xaxis_title=None,
            margin=dict(t=55, b=30, l=20, r=20)
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


def gallery(pattern):

    files = sorted(F.glob(pattern))

    for i in range(0, len(files), 2):

        for col, p in zip(
            st.columns(2),
            files[i:i + 2]
        ):

            col.image(
                str(p),
                caption=p.stem.replace("_", " ").title(),
                width="stretch"
            )

    if not files:
        st.info("No matching figures found.")


def comparison_filename():

    if (R / "extended_final_comparison.csv").exists():
        return "extended_final_comparison.csv"

    return "advanced_comparison.csv"


pages = [
    "Overview",
    "Dataset Analytics",
    "Algorithm Comparison",
    "Proposed SHP-LAR",
    "Accuracy Evaluation",
    "Sensitivity Analysis",
    "Statistical Validation",
    "Scalability Analysis",
    "Network Visualization",
    "Community Explorer",
    "Research Gallery",
    "Export Results"
]

st.sidebar.title("SHP-LAR / Research Lab")

page = st.sidebar.radio(
    "Research modules",
    pages
)

st.sidebar.divider()

st.sidebar.caption(
    "Signed community detection • Reddit SNAP"
)

st.sidebar.caption(
    f"{len(pages)} research modules"
)

st.title(page)

st.caption(
    "SNTP Final Project | Signed graph community "
    "detection and localized attention refinement"
)


# ==========================================
# 01. OVERVIEW
# ==========================================

if page == "Overview":

    p = R / "dataset_statistics.json"

    if p.exists():

        s = json.loads(
            p.read_text(encoding="utf-8")
        )

        cols = st.columns(2)

        cols[0].metric(
            "Subreddits",
            f"{s.get('nodes', 0):,}"
        )

        cols[1].metric(
            "Unique edges",
            f"{s.get('unique_undirected_edges', 0):,}"
        )

        cols = st.columns(2)

        cols[0].metric(
            "Interactions",
            f"{s.get('clean_interactions', 0):,}"
        )

        cols[1].metric(
            "Connected components",
            f"{s.get('connected_components', 0):,}"
        )

    comparison = load(
        R / comparison_filename()
    )

    scalability = load(
        R / "scalability_results.csv"
    )

    st.subheader("Research benchmark")

    c1, c2, c3 = st.columns(3)

    if "algorithm" in comparison:

        c1.metric(
            "Evaluated approaches",
            comparison["algorithm"].nunique()
        )

    if "network_size" in scalability:

        c2.metric(
            "Network sizes",
            scalability["network_size"].nunique()
        )

        c3.metric(
            "Scalability experiments",
            len(scalability)
        )

    st.subheader("Research pipeline")

    st.info(
        "Reddit data → Signed graph → "
        "Coarse Signed Leiden → Boundary detection → "
        "Local refinement → Evaluation"
    )

    st.markdown(
        "The multi-seed experiments indicate "
        "near-converged modularity with lower runtime. "
        "Attention has not demonstrated a statistically "
        "significant modularity advantage."
    )

    st.subheader("Signed modularity benchmark")

    if not comparison.empty:

        charts(
            comparison.sort_values(
                "signed_modularity",
                ascending=False
            ),
            "algorithm",
            ["signed_modularity"]
        )

    st.subheader("Multi-seed experiment summary")

    df = load(R / "multiseed_summary.csv")

    if not df.empty:

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )


# ==========================================
# 02. DATASET ANALYTICS
# ==========================================

elif page == "Dataset Analytics":

    show_csv("dataset_statistics.csv")
    show_csv("monthly_interactions.csv")

    for name in [
        "degree_distribution.png",
        "sentiment_distribution.png",
        "temporal_interactions.png"
    ]:

        if (F / name).exists():

            st.image(
                str(F / name),
                caption=name,
                width="stretch"
            )


# ==========================================
# 03. ALGORITHM COMPARISON
# ==========================================

elif page == "Algorithm Comparison":

    df = show_csv(
        comparison_filename()
    )

    if not df.empty and "algorithm" in df:

        algorithms = (
            df["algorithm"].unique().tolist()
        )

        selected = st.multiselect(
            "Select algorithms",
            algorithms,
            default=algorithms
        )

        filtered = df[
            df["algorithm"].isin(selected)
        ]

        charts(
            filtered,
            "algorithm",
            [
                "signed_modularity",
                "modularity",
                "signed_edge_agreement",
                "mean_conductance",
                "runtime_seconds",
                "communities"
            ]
        )

    st.caption(
        "Cluster counts differ between methods. "
        "Comparisons are descriptive, not controlled "
        "for cluster count."
    )

    st.subheader("Extended benchmark figures")

    gallery("extended_*.png")


# ==========================================
# 04. PROPOSED SHP-LAR
# ==========================================

elif page == "Proposed SHP-LAR":

    st.subheader("Proposed approaches")

    df = load(R / comparison_filename())

    if not df.empty and "algorithm" in df:

        proposed = df[
            df["algorithm"].isin([
                "Signed Leiden",
                "Proposed SHP-LAR",
                "Advanced SHP-LAR"
            ])
        ]

        st.dataframe(
            proposed,
            hide_index=True,
            width="stretch"
        )

        charts(
            proposed,
            "algorithm",
            [
                "signed_modularity",
                "signed_edge_agreement",
                "runtime_seconds"
            ]
        )

    st.subheader("Coarse refinement experiments")

    show_csv(
        "coarse_refinement_comparison.csv"
    )

    gallery("*shp_lar*training*.png")
    gallery("coarse_refinement_comparison.png")

    st.info(
        "Converged initialization showed zero accepted "
        "refinement moves in the reported run. "
        "Coarse initialization allowed beneficial moves."
    )


# ==========================================
# 05. ACCURACY EVALUATION
# ==========================================

elif page == "Accuracy Evaluation":

    df = show_csv("accuracy_summary.csv")

    charts(
        df,
        "algorithm",
        [
            "accuracy_mean",
            "NMI_mean",
            "ARI_mean"
        ]
    )

    show_csv("noise_robustness.csv")

    gallery("*accuracy*.png")
    gallery("NMI*.png")
    gallery("ARI*.png")
    gallery("noise_robustness.png")

    st.caption(
        "Ground-truth evaluation is separate from "
        "the full Reddit graph results."
    )


# ==========================================
# 06. SENSITIVITY ANALYSIS
# ==========================================

elif page == "Sensitivity Analysis":

    df = show_csv(
        "sensitivity_results.csv"
    )

    if {
        "threshold",
        "algorithm"
    }.issubset(df.columns):

        for y in [
            "signed_modularity",
            "runtime_seconds",
            "moved_nodes",
            "absolute_improvement"
        ]:

            if y in df:

                fig = px.line(
                    df.sort_values("threshold"),
                    x="threshold",
                    y=y,
                    color="algorithm",
                    markers=True
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

    gallery("sensitivity_dashboard.png")


# ==========================================
# 07. STATISTICAL VALIDATION
# ==========================================

elif page == "Statistical Validation":

    df = show_csv(
        "multiseed_summary.csv"
    )

    charts(
        df,
        "algorithm",
        [
            "signed_modularity_mean",
            "runtime_seconds_mean",
            "reference_retained_pct_mean"
        ]
    )

    show_csv(
        "multiseed_statistical_tests.csv"
    )

    gallery("multiseed*.png")

    st.caption(
        "Five paired seeds; statistical tests "
        "are exploratory."
    )


# ==========================================
# 08. SCALABILITY ANALYSIS
# ==========================================

elif page == "Scalability Analysis":

    st.markdown(
        "Evaluate classical community detection "
        "algorithms across increasing Reddit "
        "network sizes."
    )

    df = load(
        R / "scalability_results.csv"
    )

    required = {
        "algorithm",
        "network_size",
        "edge_count",
        "runtime_seconds",
        "signed_modularity"
    }

    if not df.empty and required.issubset(df.columns):

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Experiments",
            len(df)
        )

        c2.metric(
            "Algorithms",
            df["algorithm"].nunique()
        )

        c3.metric(
            "Network sizes",
            df["network_size"].nunique()
        )

        st.subheader("Experiment filters")

        algorithms = (
            df["algorithm"].unique().tolist()
        )

        sizes = sorted(
            df["network_size"].unique().tolist()
        )

        c1, c2 = st.columns(2)

        selected_algorithms = c1.multiselect(
            "Algorithms",
            algorithms,
            default=algorithms
        )

        selected_sizes = c2.multiselect(
            "Network sizes",
            sizes,
            default=sizes
        )

        filtered = df[
            df["algorithm"].isin(
                selected_algorithms
            )
            &
            df["network_size"].isin(
                selected_sizes
            )
        ].sort_values("network_size")

        if filtered.empty:

            st.info(
                "Select at least one algorithm "
                "and network size."
            )

        else:

            log_runtime = st.checkbox(
                "Logarithmic runtime scale",
                value=True
            )

            log_nodes = st.checkbox(
                "Logarithmic network size scale",
                value=False
            )

            metrics = {
                "runtime_seconds":
                    "Execution Time (seconds)",

                "signed_modularity":
                    "Signed Modularity",

                "signed_edge_agreement":
                    "Signed Edge Agreement",

                "communities":
                    "Detected Communities"
            }

            for metric, title in metrics.items():

                if metric not in filtered:
                    continue

                fig = px.line(
                    filtered,
                    x="network_size",
                    y=metric,
                    color="algorithm",
                    markers=True,
                    log_x=log_nodes,
                    log_y=(
                        log_runtime
                        and metric == "runtime_seconds"
                    ),
                    title=title,
                    hover_data=["edge_count"]
                )

                fig.update_layout(
                    xaxis_title="Network size (nodes)",
                    yaxis_title=title,
                    legend_title="Algorithm",
                    height=440
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            st.subheader("Scalability results")

            st.dataframe(
                filtered,
                hide_index=True,
                width="stretch"
            )

            st.download_button(
                "Download filtered results",
                filtered.to_csv(index=False),
                "filtered_scalability_results.csv",
                "text/csv"
            )

        st.subheader("Full network runtime")

        full = df[
            df["network_size"]
            == df["network_size"].max()
        ].sort_values("runtime_seconds")

        fig = px.bar(
            full,
            x="runtime_seconds",
            y="algorithm",
            orientation="h",
            color="algorithm",
            log_x=True,
            title="Runtime on the complete Reddit graph"
        )

        fig.update_layout(
            showlegend=False,
            yaxis={
                "categoryorder": "total descending"
            },
            xaxis_title="Runtime (seconds)"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.subheader("Generated research figures")

        gallery("scalability_*.png")

        st.warning(
            "This experiment evaluates five classical "
            "algorithms using one random seed. "
            "Graph density varies with network size. "
            "It does not independently establish "
            "the scalability of SHP-LAR."
        )

    else:

        st.info(
            "Run experiments/run_scalability.py "
            "to generate the required results."
        )


# ==========================================
# 09. NETWORK VISUALIZATION
# ==========================================

elif page == "Network Visualization":

    p = F / "interactive_network.html"

    st.caption(
        "Sampled graph for browser responsiveness; "
        "not the complete graph."
    )

    if p.exists():

        components.html(
            p.read_text(encoding="utf-8"),
            height=780,
            scrolling=True
        )

    else:

        st.warning(
            "Run experiments/run_network_visualization.py first."
        )


# ==========================================
# 10. COMMUNITY EXPLORER
# ==========================================

elif page == "Community Explorer":

    files = sorted(
        R.glob("*communities.csv")
    )

    if not files:

        st.warning(
            "No community partitions found."
        )

    else:

        p = st.selectbox(
            "Partition",
            files,
            format_func=lambda p: p.stem
        )

        df = load(p)

        nodes = load(
            ROOT / "data/processed/nodes.csv"
        )

        if {
            "node_id",
            "community"
        }.issubset(df.columns):

            if {
                "node_id",
                "subreddit"
            }.issubset(nodes.columns):

                df = df.merge(
                    nodes[["node_id", "subreddit"]],
                    on="node_id",
                    how="left"
                )

            counts = df["community"].value_counts()

            st.metric(
                "Communities",
                len(counts)
            )

            fig = px.bar(
                counts.head(20)
                .rename_axis("community")
                .reset_index(name="nodes"),
                x="community",
                y="nodes",
                title="20 largest communities"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            query = st.text_input(
                "Search subreddit or node ID"
            )

            if query:

                df = df[
                    df["node_id"].astype(str)
                    .str.contains(query, regex=False)
                    |
                    df.get("subreddit", df["node_id"])
                    .astype(str)
                    .str.contains(
                        query,
                        case=False,
                        regex=False
                    )
                ]

            options = ["All"] + counts.index.tolist()

            choice = st.selectbox(
                "Community",
                options
            )

            if choice != "All":

                df = df[
                    df["community"] == choice
                ]

            st.caption(
                f"{len(df):,} matching nodes "
                "(first 1,000 displayed)"
            )

            st.dataframe(
                df.head(1000),
                hide_index=True,
                width="stretch"
            )

            st.download_button(
                "Export matching nodes",
                df.to_csv(index=False),
                "community_selection.csv",
                "text/csv"
            )


# ==========================================
# 11. RESEARCH GALLERY
# ==========================================

elif page == "Research Gallery":

    categories = {
        "All figures": "*.png",
        "Extended benchmark": "extended_*.png",
        "Scalability": "scalability_*.png",
        "Baseline evaluation": "baseline_*.png",
        "Sensitivity": "sensitivity_*.png",
        "Statistical validation": "multiseed_*.png",
        "Training loss": "*training*.png",
        "Accuracy": "*accuracy*.png"
    }

    selected = st.selectbox(
        "Figure category",
        list(categories.keys())
    )

    gallery(
        categories[selected]
    )


# ==========================================
# 12. EXPORT RESULTS
# ==========================================

elif page == "Export Results":

    st.subheader("Experimental research files")

    files = sorted(
        p for p in R.glob("*")
        if p.suffix in {".csv", ".json"}
    )

    if files:

        st.metric(
            "Available result files",
            len(files)
        )

        p = st.selectbox(
            "Result file",
            files,
            format_func=lambda p: p.name
        )

        if p.suffix == ".csv":

            df = load(p)

            if not df.empty:

                st.dataframe(
                    df.head(100),
                    hide_index=True,
                    width="stretch"
                )

        st.download_button(
            "Download result",
            p.read_bytes(),
            p.name,
            mime=(
                "text/csv"
                if p.suffix == ".csv"
                else "application/json"
            )
        )

    else:

        st.info(
            "No result files found."
        )
