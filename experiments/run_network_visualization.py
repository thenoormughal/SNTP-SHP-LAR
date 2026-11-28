from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
edges = pd.read_csv(ROOT / 'data/processed/signed_edges.csv')
nodes = pd.read_csv(ROOT / 'data/processed/nodes.csv', dtype={'subreddit': str})
names = nodes.set_index('node_id')['subreddit'].to_dict()
files = {'Signed Leiden':'signed_leiden_communities.csv','Proposed SHP-LAR':'shp_lar_communities.csv','Advanced SHP-LAR':'advanced_shp_lar_communities.csv','Coarse + Attention':'coarse_iter2_attention1_communities.csv'}
partitions = {}
for label, filename in files.items():
    path = ROOT / 'results' / filename
    if path.exists():
        p = pd.read_csv(path)
        partitions[label] = p.set_index('node_id')['community']
if not partitions:
    raise RuntimeError('No community partitions found')
# Select a reproducible, bounded sample of edges; retain both signs where present.
rng = np.random.default_rng(42)
parts = []
for mask in [edges.positive_weight > edges.negative_weight, edges.negative_weight > edges.positive_weight, edges.positive_weight == edges.negative_weight]:
    subset = edges.loc[mask]
    if len(subset):
        parts.append(subset.sample(n=min(180,len(subset)),random_state=42))
sample = pd.concat(parts).drop_duplicates(subset=['u','v'])
g = nx.from_pandas_edgelist(sample,'u','v')
pos = nx.spring_layout(g,seed=42,iterations=50)
fig = go.Figure()
for label, mask, color in [('Positive dominant',sample.positive_weight > sample.negative_weight,'#22c55e'),('Negative dominant',sample.negative_weight > sample.positive_weight,'#ef4444'),('Equal weights',sample.positive_weight == sample.negative_weight,'#94a3b8')]:
    x,y=[],[]
    for r in sample.loc[mask].itertuples():
        x.extend([pos[r.u][0],pos[r.v][0],None]); y.extend([pos[r.u][1],pos[r.v][1],None])
    fig.add_trace(go.Scatter(x=x,y=y,mode='lines',line=dict(color=color,width=1),name=label,hoverinfo='skip',opacity=.65))
ids=list(g.nodes)
for i,(label,p) in enumerate(partitions.items()):
    labels=p.reindex(ids)
    if labels.isna().any(): raise ValueError(f'Missing node assignments: {label}')
    colors=[f'hsl({(int(c)*137.508)%360:.1f},65%,50%)' for c in labels]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in ids],y=[pos[n][1] for n in ids],mode='markers',name=label,visible=i==0,marker=dict(size=8,color=colors,line=dict(width=.5,color='white')),text=[f'{names.get(n,n)} | Node {n} | Community {c}' for n,c in zip(ids,labels)],hovertemplate='%{text}<extra></extra>'))
buttons=[dict(label=label,method='update',args=[{'visible':[True]*3+[j==i for j in range(len(partitions))]},{'title':f'Signed network explorer — {label}'}]) for i,label in enumerate(partitions)]
fig.update_layout(template='plotly_white',title=f'Signed network explorer — {next(iter(partitions))}',updatemenus=[dict(buttons=buttons,x=0,y=1.12)],xaxis=dict(visible=False),yaxis=dict(visible=False),height=800,margin=dict(t=130,b=80),annotations=[dict(text=f'Sampled network: {len(ids):,} nodes / {len(sample):,} edges. Colors represent community IDs; IDs are not aligned across algorithms.',xref='paper',yref='paper',x=0,y=-.07,showarrow=False)])
path=OUT/'interactive_network.html'
fig.write_html(path,include_plotlyjs=True)
print(f'Network visualization saved: {path}')
