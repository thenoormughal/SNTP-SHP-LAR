from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
R, F = ROOT/'results', ROOT/'figures'
st.set_page_config(page_title='SHP-LAR | Research Lab', page_icon='🕸️', layout='wide')
st.markdown('''<style>[data-testid="stSidebar"]{background:#14243b;} [data-testid="stSidebar"] *{color:#e5edf8;} [data-testid="stMetric"]{border:1px solid #64748b44;padding:18px;border-radius:12px;} .block-container{padding-top:2rem;}</style>''',unsafe_allow_html=True)
@st.cache_data
def read_csv(path, stamp):
    return pd.read_csv(path, dtype={'subreddit':str})
def load(path):
    if not path.exists():
        st.warning(f'Missing file: {path.relative_to(ROOT)}'); return pd.DataFrame()
    try: return read_csv(str(path),path.stat().st_mtime_ns)
    except (pd.errors.EmptyDataError, ValueError, OSError) as e:
        st.warning(str(e)); return pd.DataFrame()
def show_csv(name):
    df=load(R/name)
    if not df.empty:
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button('Download '+name,(R/name).read_bytes(),name,'text/csv',key=name)
    return df
def charts(df, x, metrics, color=None):
    if x not in df: return
    for y in metrics:
        if y in df:
            fig=px.bar(df,x=x,y=y,color=color if color in df else None,barmode='group',title=y.replace('_',' ').title())
            fig.update_layout(xaxis_title=None,margin=dict(t=55,b=30,l=20,r=20))
            st.plotly_chart(fig,use_container_width=True)
def gallery(pattern):
    files=sorted(F.glob(pattern))
    for i in range(0,len(files),2):
        for col,p in zip(st.columns(2),files[i:i+2]):
            col.image(str(p),caption=p.stem.replace('_',' ').title(),use_container_width=True)
    if not files: st.info('No matching figures found.')
pages=['Overview','Dataset Analytics','Algorithm Comparison','Proposed SHP-LAR','Accuracy Evaluation','Sensitivity Analysis','Statistical Validation','Network Visualization','Community Explorer','Research Gallery','Export Results']
st.sidebar.title('SHP-LAR / Research Lab')
page=st.sidebar.radio('Research modules',pages)
st.sidebar.caption('Signed community detection • Reddit SNAP')
st.title(page)
st.caption('SNTP Final Project | Signed graph community detection and localized attention refinement')
if page=='Overview':
    p=R/'dataset_statistics.json'
    if p.exists():
        s=json.loads(p.read_text())
        for c,(k,label) in zip(st.columns(4),[('nodes','Subreddits'),('unique_undirected_edges','Unique edges'),('clean_interactions','Interactions'),('connected_components','Components')]):
            c.metric(label,f'{s.get(k,0):,}')
    st.subheader('Research pipeline')
    st.info('Reddit data → Signed graph → Coarse Signed Leiden → Boundary detection → Local refinement → Evaluation')
    st.markdown('The multi-seed experiments indicate near-converged modularity with lower runtime. Attention has not demonstrated a statistically significant modularity advantage.')
    df=load(R/'multiseed_summary.csv')
    if not df.empty: st.dataframe(df,use_container_width=True,hide_index=True)
elif page=='Dataset Analytics':
    show_csv('dataset_statistics.csv'); show_csv('monthly_interactions.csv')
    for name in ['degree_distribution.png','sentiment_distribution.png','temporal_interactions.png']:
        if (F/name).exists(): st.image(str(F/name),caption=name)
elif page=='Algorithm Comparison':
    df=show_csv('advanced_comparison.csv')
    if not df.empty and 'algorithm' in df:
        selected=st.multiselect('Algorithms',df.algorithm.unique().tolist(),default=df.algorithm.unique().tolist())
        charts(df[df.algorithm.isin(selected)],'algorithm',['signed_modularity','modularity','signed_edge_agreement','mean_conductance','runtime_seconds','communities'])
    st.caption('Cluster counts differ between methods; comparisons are descriptive, not controlled for cluster count.')
elif page=='Proposed SHP-LAR':
    show_csv('coarse_refinement_comparison.csv'); gallery('*shp_lar*training*.png'); gallery('coarse_refinement_comparison.png')
    st.info('Converged initialization showed zero accepted refinement moves in the reported run. Coarse initialization allowed beneficial moves.')
elif page=='Accuracy Evaluation':
    df=show_csv('accuracy_summary.csv'); charts(df,'algorithm',['accuracy_mean','NMI_mean','ARI_mean']); show_csv('noise_robustness.csv'); gallery('*accuracy*.png'); gallery('NMI*.png'); gallery('ARI*.png'); gallery('noise_robustness.png')
    st.caption('Ground-truth evaluation is separate from the full Reddit graph results.')
elif page=='Sensitivity Analysis':
    df=show_csv('sensitivity_results.csv')
    if {'threshold','algorithm'}.issubset(df.columns):
        for y in ['signed_modularity','runtime_seconds','moved_nodes','absolute_improvement']:
            if y in df: st.plotly_chart(px.line(df.sort_values('threshold'),x='threshold',y=y,color='algorithm',markers=True),use_container_width=True)
    gallery('sensitivity_dashboard.png')
elif page=='Statistical Validation':
    df=show_csv('multiseed_summary.csv'); charts(df,'algorithm',['signed_modularity_mean','runtime_seconds_mean','reference_retained_pct_mean']); show_csv('multiseed_statistical_tests.csv'); gallery('multiseed*.png')
    st.caption('Five paired seeds; statistical tests are exploratory.')
elif page=='Network Visualization':
    p=F/'interactive_network.html'
    st.caption('Sampled graph for browser responsiveness; not the complete graph.')
    if p.exists(): components.html(p.read_text(encoding='utf-8'),height=780,scrolling=True)
    else: st.warning('Run experiments/run_network_visualization.py first.')
elif page=='Community Explorer':
    files=sorted(R.glob('*communities.csv'))
    if not files: st.warning('No community partitions found.')
    else:
        p=st.selectbox('Partition',files,format_func=lambda p:p.stem)
        df=load(p); nodes=load(ROOT/'data/processed/nodes.csv')
        if {'node_id','community'}.issubset(df.columns):
            if {'node_id','subreddit'}.issubset(nodes.columns): df=df.merge(nodes[['node_id','subreddit']],on='node_id',how='left')
            counts=df.community.value_counts(); st.metric('Communities',len(counts)); st.plotly_chart(px.bar(counts.head(20).rename_axis('community').reset_index(name='nodes'),x='community',y='nodes',title='20 largest communities'),use_container_width=True)
            query=st.text_input('Search subreddit or node ID')
            if query: df=df[df.node_id.astype(str).str.contains(query,regex=False) | df.get('subreddit',df.node_id).astype(str).str.contains(query,case=False,regex=False)]
            options=['All']+counts.index.tolist(); choice=st.selectbox('Community',options)
            if choice!='All': df=df[df.community==choice]
            st.caption(f'{len(df):,} matching nodes (first 1,000 displayed)'); st.dataframe(df.head(1000),hide_index=True,use_container_width=True)
            st.download_button('Export matching nodes',df.to_csv(index=False),'community_selection.csv','text/csv')
elif page=='Research Gallery': gallery('*.png')
else:
    files=sorted(p for p in R.glob('*') if p.suffix in {'.csv','.json'})
    if files:
        p=st.selectbox('Result file',files,format_func=lambda p:p.name); st.download_button('Download result',p.read_bytes(),p.name)
    else: st.info('No result files found.')
