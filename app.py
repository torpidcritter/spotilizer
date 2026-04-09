import streamlit as st
import pandas as pd
import urllib.parse
from services.predictor import predict_popularity, _model as trained_model
from services.batch_predictor import process_batch
from services.explain import get_global_feature_importance

# Configuration & State Cache Initialization
st.set_page_config(page_title="Spotlizer Analytics", layout="wide", initial_sidebar_state="collapsed")

# Initialize session state keys
if 'processed_df' not in st.session_state:
    st.session_state['processed_df'] = None
if 'filtered_df' not in st.session_state:
    st.session_state['filtered_df'] = None
if 'last_file_id' not in st.session_state:
    st.session_state['last_file_id'] = None
if 'active_tab' not in st.session_state:
    st.session_state['active_tab'] = "Ingestion"

# Inject Advanced Aesthetic CSS Configuration
st.markdown("""
<style>
    /* Hide Default Sidebar */
    [data-testid="stSidebar"] { display: none; }
    
    /* Global Reset & Performance Constraints */
    * { 
        transition: transform 0.25s cubic-bezier(0.2, 0.8, 0.2, 1),
                    opacity 0.25s cubic-bezier(0.2, 0.8, 0.2, 1),
                    background-color 0.25s cubic-bezier(0.2, 0.8, 0.2, 1),
                    box-shadow 0.25s cubic-bezier(0.2, 0.8, 0.2, 1),
                    border-color 0.25s cubic-bezier(0.2, 0.8, 0.2, 1);
    }
    
    .stApp { 
        background-color: #0c0c0c !important; 
        background-image: radial-gradient(circle at top center, #161616 0%, #0c0c0c 100%);
    }
    
    /* Minimal Horizontal Header Glow Section (Matched to Reference) */
    .main-header {
        text-align: center;
        padding: 40px 0 30px 0;
        background: radial-gradient(ellipse 80% 30% at center, rgba(29,185,84,0.12) 0%, rgba(12, 12, 12, 0) 70%);
        background-position: center;
        background-repeat: no-repeat;
    }
    .main-title { 
        font-size: 34px; 
        font-weight: 950; 
        letter-spacing: -0.5px; 
        margin-bottom: 8px; 
        color: #fff;
        text-transform: uppercase;
    }
    .main-byline { 
        font-size: 10px; 
        color: #666; 
        text-transform: uppercase; 
        letter-spacing: 4px; 
        font-weight: 800;
        margin-bottom: 25px;
        opacity: 0.8;
    }

    /* Top Navigation Pills (Manual Centering & Style) */
    [data-testid="stRadio"] {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    
    [data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        justify-content: center !important;
        align-items: center !important;
        gap: 16px !important;
        width: 100% !important;
    }
    
    /* Hide specific Streamlit radio UI elements */
    [data-testid="stRadio"] label[data-testid="stWidgetLabel"] { display: none !important; }
    div[role="radiogroup"] label > div:first-child { display: none !important; }
    
    /* Base Pill Style */
    .stRadio label {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid #282828 !important;
        padding: 10px 32px !important;
        border-radius: 40px !important;
        color: #aaa !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        cursor: pointer !important;
        margin: 0 !important;
        line-height: normal !important;
        transition: all 0.25s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    
    .stRadio label:hover {
        background: rgba(255,255,255,0.08) !important;
        color: #fff !important;
        border-color: #444 !important;
    }

    /* Active Tab State (Targeting BOTH input state and checked label) */
    div[role="radiogroup"] input:checked + label,
    div[role="radiogroup"] label[data-checked="true"] {
        background-color: #1DB954 !important;
        color: white !important;
        border-color: #1DB954 !important;
        box-shadow: 0 4px 15px rgba(29, 185, 84, 0.3) !important;
    }

    /* Ensure text visibility inside the pill */
    .stRadio label div[data-testid="stMarkdownContainer"] p { 
        margin-bottom: 0px !important; 
        color: inherit !important;
        font-size: inherit !important;
        font-weight: inherit !important;
    }

    /* Streamlit Button Restyling (Green only on active) */
    button[kind="primary"] {
        background-color: #1a1a1a !important;
        border: 1px solid #333 !important;
        color: white !important;
        padding: 10px 24px !important;
    }
    button[kind="primary"]:hover {
        background-color: #252525 !important;
        border-color: #555 !important;
        color: white !important;
    }
    button[kind="primary"]:active {
        background-color: #1DB954 !important;
        border-color: #1DB954 !important;
        color: white !important;
        transform: scale(0.98);
        box-shadow: 0 2px 10px rgba(29, 185, 84, 0.3);
    }

    button[kind="secondary"] {
        background-color: transparent !important;
        border: 1px solid #333 !important;
        color: #ddd !important;
        padding: 8px 18px !important;
    }
    button[kind="secondary"]:hover {
        background-color: rgba(255,255,255,0.06) !important;
        border-color: #666 !important;
        color: white !important;
    }
    button[kind="secondary"]:active {
        background-color: #1DB954 !important;
        border-color: #1DB954 !important;
        color: white !important;
        transform: scale(0.98);
    }
    
    /* Play Button link style */
    a[data-testid="stLinkButton"] > button {
        background-color: #1a1a1a !important;
        border: 1px solid #333 !important;
        color: white !important;
        border-radius: 40px !important;
        font-weight: 700 !important;
        font-size: 14px !important;
    }
    a[data-testid="stLinkButton"] > button:hover {
        background-color: #252525 !important;
        border-color: #555 !important;
        color: white !important;
    }
    a[data-testid="stLinkButton"] > button:active {
        background-color: #1DB954 !important;
        border-color: #1DB954 !important;
        transform: scale(0.96);
    }

    /* Balanced Glass Cards */
    .glass-card {
        background: rgba(20, 20, 20, 0.7);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 20px;
    }
    .glass-card:hover {
        border-color: rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .section-title {
        font-size: 13px;
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #777;
        margin-bottom: 20px;
    }

    /* Unified Readable Sliders */
    .stSlider [data-testid="stMarkdownContainer"] { color: #888; font-weight: 700; font-size: 13px;}
    .stSlider { padding-bottom: 12px; }
    
    /* Vertically Aligned Result Card */
    .catalog-card {
        background: #121212;
        border-radius: 14px;
        padding: 16px 24px;
        margin-bottom: 12px;
        border: 1px solid #252525;
    }
    .catalog-card:hover {
        background: #181818;
        border-color: #383838;
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    }
    
    /* Force Streamlit Columns inside catalog-card to vertically align middle */
    div.catalog-card-wrapper > div > div[data-testid="stHorizontalBlock"] {
        align-items: center !important;
    }

    /* Metrics Refinement */
    .metric-bubble {
        background: #0f0f0f;
        border: 1px solid #1a1a1a;
        padding: 22px;
        border-radius: 16px;
        text-align: center;
    }
    .metric-val { font-size: 30px; font-weight: 900; color: #1DB954; line-height: 1; margin-bottom: 8px; }
    .metric-lab { font-size: 10px; color: #666; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 800;}

    /* Premium Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #333; border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: #444; }
</style>
""", unsafe_allow_html=True)

def generate_spotify_url(row):
    track_id = row.get('track_id')
    if pd.notnull(track_id) and str(track_id).strip():
        return f"https://open.spotify.com/track/{track_id}"
    track_name = row.get('track_name', row.get('song_name', ''))
    artists = row.get('artists', row.get('artist_name', ''))
    if (pd.notnull(track_name) and str(track_name).strip()) or (pd.notnull(artists) and str(artists).strip()):
        query = f"{track_name} {artists}".strip()
        encoded_query = urllib.parse.quote(query)
        return f"https://open.spotify.com/search/{encoded_query}"
    return ""

# --- CENTERED REFINED HEADER ---
st.markdown("""
<div class="main-header">
    <div class="main-title">SPOTLIZER</div>
    <div class="main-byline">Audio Feature Analysis and Track Potential Assessment</div>
</div>
""", unsafe_allow_html=True)

# --- TOP NAVIGATION (RESTORED NAMES) ---
nav_container = st.container()
with nav_container:
    nav_selection = st.radio(
        "Navigation",
        ["Ingestion", "Filtering & Discovery", "Insights"],
        horizontal=True,
        key="top_nav_radio",
        label_visibility="collapsed"
    )

# -----------------
# VIEW: Ingestion
# -----------------
if nav_selection == "Ingestion":
    st.markdown("<div style='max-width: 800px; margin: 0 auto;'>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'><div class='section-title'>Source Configuration</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)
    
    target_data = None
    if uploaded_file is not None:
        target_data = uploaded_file
        current_file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    else:
        import os
        if os.path.exists("spotify.csv"):
            target_data = "spotify.csv"
            current_file_id = "local_default_v1"
        else:
            current_file_id = None

    if target_data:
        if st.session_state.get('last_file_id') != current_file_id or st.session_state['processed_df'] is None:
            with st.spinner("Decoding audio features..."):
                try:
                    df_raw = pd.read_csv(target_data)
                    df_raw.columns = df_raw.columns.str.strip().str.lower()
                    
                    success, result = process_batch(df_raw)
                    if success:
                        result['spotify_url'] = result.apply(generate_spotify_url, axis=1)
                        st.session_state['processed_df'] = result
                        st.session_state['last_file_id'] = current_file_id
                        st.session_state['filtered_df'] = None
                        
                        st.markdown(f"""
                            <div class="glass-card" style="border-left: 4px solid #1DB954; padding: 20px;">
                                <div style="color: #1DB954; font-weight: 800; font-size: 15px; margin-bottom: 8px;">Dataset Processed Successfully</div>
                                <div style="color: #888; font-size: 13px;">
                                    {len(result)} tracks indexed • {len(df_raw.columns)} features analyzed • Model inference active
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        with st.expander("Show developer preview"):
                            st.dataframe(df_raw.head(10), use_container_width=True)
                    else:
                        st.error(f"Inference Failure: {result}")
                except Exception as e:
                    st.error(f"Ingest Error: {e}")
        
        if st.session_state['processed_df'] is not None:
            pdf = st.session_state['processed_df']
            st.markdown("<div style='margin-top:20px' class='section-title'>Telemetry Overview</div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"<div class='metric-bubble'><div class='metric-val'>{len(pdf)}</div><div class='metric-lab'>Loaded Nodes</div></div>", unsafe_allow_html=True)
            with m2:
                gems = len(pdf[pdf['final_label'] == 'High Potential Track'])
                st.markdown(f"<div class='metric-bubble'><div class='metric-val'>{gems}</div><div class='metric-lab'>High Potential</div></div>", unsafe_allow_html=True)
            with m3:
                labelled = pdf['final_label'].nunique()
                st.markdown(f"<div class='metric-bubble'><div class='metric-val'>{labelled}</div><div class='metric-lab'>Cluster Segments</div></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------
# VIEW: Filtering & Discovery
# -----------------
elif nav_selection == "Filtering & Discovery":
    if st.session_state['processed_df'] is None:
        st.markdown("<div style='text-align:center; padding: 100px;'><div style='color: #444; font-size: 14px; font-weight:900;'>ARCHIVE OFFLINE. INITIALIZE SOURCE.</div></div>", unsafe_allow_html=True)
    else:
        df_active = st.session_state['processed_df'].copy()
        
        col_ctrl, col_res = st.columns([1, 2.3], gap="medium")
        
        with col_ctrl:
            st.markdown("<div class='glass-card'><div class='section-title'>Thresholds</div>", unsafe_allow_html=True)
            f_dance = st.slider("Danceability", 0, 10, 0) / 10.0
            f_eng = st.slider("Energy", 0, 10, 0) / 10.0
            f_aco = st.slider("Acousticness", 0, 10, 0) / 10.0
            f_val = st.slider("Mood", 0, 10, 0) / 10.0
            f_pop = st.slider("Popularity", 0, 10, 0)
            st.markdown("---")
            search_click = st.button("Apply Set", type="primary", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='glass-card'><div class='section-title'>Discovery</div>", unsafe_allow_html=True)
            d_target = st.selectbox("Target Outcome", ["All", "High Potential Track", "Established Track"], index=1)
            d_click = st.button("Run Scan Sequence", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_res:
            st.markdown("<div class='glass-card'><div class='section-title'>Result Catalog</div>", unsafe_allow_html=True)
            
            if search_click or d_click or st.session_state['filtered_df'] is None:
                from services.filter_engine import apply_filters_and_sort
                f_dict = {
                    'min_danceability': f_dance, 'min_energy': f_eng, 'min_acousticness': f_aco,
                    'min_valence': f_val, 'min_popularity': f_pop * 10, 'max_popularity': 100,
                    'sort_by': 'popularity', 'sort_order': 'descending'
                }
                if d_click:
                    from services.discovery_engine import discover_tracks
                    prefs = {'classification': d_target, 'max_popularity': 100, 'min_confidence': 0.0}
                    st.session_state['filtered_df'] = discover_tracks(df_active, prefs)
                else:
                    st.session_state['filtered_df'] = apply_filters_and_sort(df_active, f_dict)

            results = st.session_state['filtered_df']
            
            if results is not None:
                is_abs = results['is_absolute_fallback'].any() if 'is_absolute_fallback' in results.columns else False
                is_fallback = results['is_fallback'].any() if 'is_fallback' in results.columns else False
                
                status_color = "#1DB954" if not is_fallback else "#ffcc00"
                if is_abs: status_color = "#ff4b4b"
                
                st.markdown(f"<div style='font-size:11px; margin-bottom:16px; color:{status_color}; font-weight:900; text-transform:uppercase; letter-spacing:1.5px;'>Matched Entries: {len(results)}</div>", unsafe_allow_html=True)
                
                if results.empty:
                    st.info("No matching audio Nodes.")
                else:
                    with st.container(height=650, border=False):
                        for _, row in results.head(100).iterrows():
                            name = row.get('track_name', row.get('song_name', 'Unknown'))
                            artist = row.get('artists', row.get('artist_name', 'Unknown'))
                            pop = row.get('popularity', 0)
                            conf = float(row.get('model_confidence', 0.0))
                            label = row.get('final_label', 'Unknown')
                            url = row.get('spotify_url', '')
                            
                            # Card container wrapper for generic vertical alignment via CSS
                            st.markdown(f'<div class="catalog-card-wrapper"><div class="catalog-card">', unsafe_allow_html=True)
                            c1, c2 = st.columns([4, 1], vertical_alignment="center")
                            with c1:
                                st.markdown(f"""
                                    <div style="font-weight: 800; font-size: 17px; color: white; letter-spacing:-0.4px;">{name}</div>
                                    <div style="color: #777; font-size: 13px; margin-top:4px; font-weight:600;">{artist} • <span style="color:#1DB954;">{label}</span></div>
                                    <div style="display: flex; gap: 20px; margin-top: 12px;">
                                        <div style="font-size:11px; color:#666; text-transform:uppercase; letter-spacing:0.8px; font-weight:800;">Popularity <span style="color:white;">{pop}</span></div>
                                        <div style="font-size:11px; color:#666; text-transform:uppercase; letter-spacing:0.8px; font-weight:800;">Confidence <span style="color:#1DB954;">{conf*100:.1f}%</span></div>
                                    </div>
                                """, unsafe_allow_html=True)
                            with c2:
                                if url:
                                    st.link_button("Play", url, use_container_width=True)
                                else:
                                    st.markdown("<div style='color:#333; font-size:9px; text-align:right;'>N/A</div>", unsafe_allow_html=True)
                            st.markdown('</div></div>', unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

# -----------------
# VIEW: Insights
# -----------------
elif nav_selection == "Insights":
    st.markdown("<div style='max-width: 1000px; margin: 0 auto;'>", unsafe_allow_html=True)
    col_feat, col_arch = st.columns(2, gap="medium")
    with col_feat:
        st.markdown("<div class='glass-card'><div class='section-title'>Feature Weights</div>", unsafe_allow_html=True)
        if trained_model is not None:
            importance_df = get_global_feature_importance(trained_model)
            if importance_df is not None:
                st.bar_chart(importance_df.set_index('Feature'), color="#1DB954")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_arch:
        st.markdown("<div class='glass-card'><div class='section-title'>Network Logic</div>", unsafe_allow_html=True)
        st.markdown("""
        Spotlizer maps audio signatures to viability outcome clusters using recursive ensemble evaluation.
        
        - **Pipeline**: Coerced numeric coercion.
        - **Inference**: Probability density synthesis.
        - **Registry**: Outcome clustering.
        """)
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
