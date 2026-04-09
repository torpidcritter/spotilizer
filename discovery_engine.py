import pandas as pd

def discover_tracks(df, preferences):
    """
    Focused discovery workflow to find matching candidate tracks based on a predefined profile.
    
    Args:
        df: Processed DataFrame.
        preferences: Dictionary defining the desired structural profile.
        
    Returns:
        DataFrame: Candidates sorted by descending confidence.
    """
    discovery_df = df.copy()
    initial_rows = len(discovery_df)
    
    # Standardize types
    numeric_cols = ['danceability', 'energy', 'acousticness', 'valence', 'tempo', 'popularity', 'model_confidence']
    for col in numeric_cols:
        if col in discovery_df.columns:
            discovery_df[col] = pd.to_numeric(discovery_df[col], errors='coerce')
    
    def run_discovery(d_df, prefs):
        work_df = d_df.copy()
        classes = prefs.get('classification', 'All')
        if classes != 'All' and 'final_label' in work_df.columns:
            work_df['final_label'] = work_df['final_label'].astype(str).str.strip()
            work_df = work_df[work_df['final_label'].str.lower() == classes.lower()]
            
        if 'popularity' in work_df.columns:
            work_df = work_df[work_df['popularity'] <= prefs.get('max_popularity', 100)]
            
        quality = [
            ('model_confidence', prefs.get('min_confidence', 0.0)),
            ('danceability', preferences.get('min_danceability', 0.0)),
            ('energy', preferences.get('min_energy', 0.0)),
            ('valence', preferences.get('min_valence', 0.0)),
        ]
        for c, mi in quality:
            if c in work_df.columns:
                mask = work_df[c] >= mi
                work_df = work_df[mask.fillna(False)]
                
        if 'tempo' in work_df.columns:
            ma_t = prefs.get('max_tempo', 300.0)
            mi_t = prefs.get('min_tempo', 0.0)
            mask = (work_df['tempo'] >= mi_t) & (work_df['tempo'] <= ma_t)
            work_df = work_df[mask.fillna(False)]
        return work_df

    # 1. Strict
    res = run_discovery(discovery_df, preferences)
    
    # 2. Relaxed (Ignore class, min conf, min features)
    if res.empty and initial_rows > 0:
        relaxed_prefs = preferences.copy()
        relaxed_prefs['classification'] = 'All'
        relaxed_prefs['min_confidence'] = 0.0
        relaxed_prefs['min_danceability'] = 0.0
        relaxed_prefs['min_energy'] = 0.0
        relaxed_prefs['min_valence'] = 0.0
        res = run_discovery(discovery_df, relaxed_prefs)
        if not res.empty:
            res['is_fallback'] = True

    # 3. Absolute (Global Top Ranked)
    if res.empty and initial_rows > 0:
        res = discovery_df.head(50).copy()
        res['is_fallback'] = True
        res['is_absolute_fallback'] = True

    if 'model_confidence' in res.columns:
        res = res.sort_values(by='model_confidence', ascending=False)
        
    return res




