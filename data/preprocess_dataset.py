
from pathlib import Path
import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

for folder in [PROCESSED, RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

FILES = [
    "soc-redditHyperlinks-body.tsv",
    "soc-redditHyperlinks-title.tsv"
]

COLUMNS = [
    "SOURCE_SUBREDDIT",
    "TARGET_SUBREDDIT",
    "TIMESTAMP",
    "LINK_SENTIMENT"
]

# 1. Load original datasets

frames = []

for filename in FILES:
    print(f"\nLoading {filename}...")

    df = pd.read_csv(
        RAW / filename,
        sep="\t",
        usecols=COLUMNS
    )

    df["LINK_TYPE"] = (
        "body" if "body" in filename else "title"
    )

    frames.append(df)

    print(f"Records: {len(df):,}")

data = pd.concat(frames, ignore_index=True)

raw_records = len(data)

# 2. Clean dataset

data["TIMESTAMP"] = pd.to_datetime(
    data["TIMESTAMP"], errors="coerce"
)

data["LINK_SENTIMENT"] = pd.to_numeric(
    data["LINK_SENTIMENT"], errors="coerce"
)

data = data.dropna(subset=COLUMNS)

data = data[
    data["LINK_SENTIMENT"].isin([-1, 1])
].copy()

invalid_records = raw_records - len(data)

self_loops = int(
    (
        data["SOURCE_SUBREDDIT"]
        == data["TARGET_SUBREDDIT"]
    ).sum()
)

data = data[
    data["SOURCE_SUBREDDIT"]
    != data["TARGET_SUBREDDIT"]
].copy()

# Preserve repeated interactions as edge weights

# 3. Assign numerical node IDs

nodes = sorted(
    set(data["SOURCE_SUBREDDIT"])
    | set(data["TARGET_SUBREDDIT"])
)

node_map = {
    name: idx for idx, name in enumerate(nodes)
}

data["source"] = (
    data["SOURCE_SUBREDDIT"].map(node_map)
)

data["target"] = (
    data["TARGET_SUBREDDIT"].map(node_map)
)

data["sign"] = data["LINK_SENTIMENT"].astype(int)

pd.DataFrame({
    "node_id": range(len(nodes)),
    "subreddit": nodes
}).to_csv(
    PROCESSED / "nodes.csv",
    index=False
)

# 4. Preserve directed temporal interactions

data[
    ["source", "target", "TIMESTAMP",
     "sign", "LINK_TYPE"]
].to_csv(
    PROCESSED / "directed_interactions.csv",
    index=False
)

# 5. Build weighted undirected signed edges

source = data["source"].to_numpy()
target = data["target"].to_numpy()

data["u"] = np.minimum(source, target)
data["v"] = np.maximum(source, target)

data["positive"] = (
    data["sign"] == 1
).astype(int)

data["negative"] = (
    data["sign"] == -1
).astype(int)

edges = data.groupby(
    ["u", "v"], as_index=False
).agg(
    positive_weight=("positive", "sum"),
    negative_weight=("negative", "sum")
)

edges["total_weight"] = (
    edges["positive_weight"]
    + edges["negative_weight"]
)

edges.to_csv(
    PROCESSED / "signed_edges.csv",
    index=False
)

# 6. Structural network analysis

G = nx.from_pandas_edgelist(
    edges,
    source="u",
    target="v",
    edge_attr=[
        "positive_weight",
        "negative_weight",
        "total_weight"
    ]
)

G.add_nodes_from(range(len(nodes)))

degrees = np.array([
    degree for _, degree in G.degree()
])

positive_count = int(
    (data["sign"] == 1).sum()
)

negative_count = int(
    (data["sign"] == -1).sum()
)

components = list(nx.connected_components(G))

stats = {
    "raw_records": raw_records,
    "invalid_records_removed": invalid_records,
    "self_loops_removed": self_loops,
    "clean_interactions": len(data),
    "nodes": G.number_of_nodes(),
    "unique_undirected_edges": G.number_of_edges(),
    "positive_interactions": positive_count,
    "negative_interactions": negative_count,
    "positive_percentage": round(
        100 * positive_count / len(data), 4
    ),
    "negative_percentage": round(
        100 * negative_count / len(data), 4
    ),
    "density": nx.density(G),
    "average_degree": float(degrees.mean()),
    "maximum_degree": int(degrees.max()),
    "connected_components": len(components),
    "largest_component_nodes": max(
        map(len, components)
    ),
    "start_date": str(data["TIMESTAMP"].min()),
    "end_date": str(data["TIMESTAMP"].max())
}

with open(
    RESULTS / "dataset_statistics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(stats, file, indent=4)

pd.DataFrame(
    list(stats.items()),
    columns=["Metric", "Value"]
).to_csv(
    RESULTS / "dataset_statistics.csv",
    index=False
)

# 7. Sentiment label distribution

plt.figure(figsize=(7, 5))

plt.bar(
    ["Neutral/Positive", "Negative"],
    [positive_count, negative_count],
    color=["#2E8B57", "#C0392B"]
)

plt.ylabel("Number of interactions")
plt.title("Reddit Interaction Label Distribution")
plt.tight_layout()

plt.savefig(
    FIGURES / "sentiment_distribution.png",
    dpi=300
)

plt.close()

# 8. Degree distribution

values, counts = np.unique(
    degrees[degrees > 0],
    return_counts=True
)

plt.figure(figsize=(7, 5))
plt.loglog(values, counts, "o", markersize=3)
plt.xlabel("Node degree (log scale)")
plt.ylabel("Frequency (log scale)")
plt.title("Reddit Network Degree Distribution")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "degree_distribution.png",
    dpi=300
)

plt.close()

# 9. Temporal interaction analysis

monthly = data.groupby([
    data["TIMESTAMP"].dt.to_period("M"),
    "sign"
]).size().unstack(fill_value=0)

monthly = monthly.reindex(
    columns=[1, -1],
    fill_value=0
)

monthly.columns = [
    "Neutral/Positive", "Negative"
]

monthly.to_csv(
    RESULTS / "monthly_interactions.csv"
)

monthly.index = monthly.index.to_timestamp()

ax = monthly.plot(
    figsize=(10, 5),
    color=["#2E8B57", "#C0392B"]
)

ax.set_title("Monthly Reddit Interactions")
ax.set_xlabel("Month")
ax.set_ylabel("Number of interactions")

plt.tight_layout()

plt.savefig(
    FIGURES / "temporal_interactions.png",
    dpi=300
)

plt.close()

# 10. Display actual results

print("\n" + "=" * 55)
print("DATASET PREPROCESSING RESULTS")
print("=" * 55)

for key, value in stats.items():
    print(f"{key:30}: {value}")

print("\nPreprocessing completed successfully!")
print(f"Processed data: {PROCESSED}")
print(f"Statistics: {RESULTS}")
print(f"Figures: {FIGURES}")

