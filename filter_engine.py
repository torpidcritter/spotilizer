import pandas as pd

def apply_filters_and_sort(df, filters):
    """
    Applies comprehensive filtering and sorting to the processed dataset.
    
    Args:
        df: Processed pandas DataFrame.
        filters (dict): Dictionary containing various filter constraints and sort configurations.
        
    Returns:
        DataFrame: The queried and sorted dataset.
    """
    filtered_df = df.copy()
    initial_rows = len(filtered_df)
    
    # Standardize types
    numeric_cols = ['danceability', 'energy', 'acousticness', 'valence', 'tempo', 'popularity', 'model_confidence']
    for col in numeric_cols:
        if col in filtered_df.columns:
            filtered_df[col] = pd.to_numeric(filtered_df[col], errors='coerce')

    def run_filter(df_target, current_filters):
        d_df = df_target.copy()
        cf = current_filters.get('classification', 'All')
        if cf != "All" and 'final_label' in d_df.columns:
            d_df = d_df[d_df['final_label'].astype(str).str.strip().str.lower() == cf.lower()]
            
        range_configs = [
            ('popularity', 'min_popularity', 'max_popularity', 0, 100),
            ('danceability', 'min_danceability', 'max_danceability', 0.0, 1.0),
            ('energy', 'min_energy', 'max_energy', 0.0, 1.0),
            ('acousticness', 'min_acousticness', 'max_acousticness', 0.0, 1.0),
            ('valence', 'min_valence', 'max_valence', 0.0, 1.0),
            ('tempo', 'min_tempo', 'max_tempo', 0.0, 300.0),
            ('model_confidence', 'min_confidence', 'max_confidence', 0.0, 1.0),
        ]
        for col, min_key, max_key, d_min, d_max in range_configs:
            if col in d_df.columns:
                mi = current_filters.get(min_key, d_min)
                ma = current_filters.get(max_key, d_max)
                mask = (d_df[col] >= mi) & (d_df[col] <= ma)
                d_df = d_df[mask.fillna(False)]
        return d_df

    # 1. Strict
    res = run_filter(filtered_df, filters)
    
    # 2. Relaxed
    if res.empty and initial_rows > 0:
        rel_filters = filters.copy()
        rel_filters['classification'] = 'All'
        rel_filters['min_confidence'] = 0.0
        rel_filters['min_popularity'] = 0
        res = run_filter(filtered_df, rel_filters)
        if not res.empty:
            res['is_fallback'] = True

    # 3. Absolute Last Resort (Top entries)
    if res.empty and initial_rows > 0:
        res = filtered_df.head(50).copy()
        res['is_fallback'] = True
        res['is_absolute_fallback'] = True

    # Sorting
    sort_by = filters.get('sort_by', 'popularity')
    sort_order = filters.get('sort_order', 'descending')
    if sort_by in res.columns:
        res = res.sort_values(by=sort_by, ascending=(sort_order == "ascending"))
        
    return res




