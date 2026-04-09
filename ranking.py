import pandas as pd

def rank_hidden_gems(df):
    """
    Ranks the detected high potential tracks from the batch dataset based on prediction confidence.
    
    Args:
        df: Processed DataFrame containing 'final_label' and 'model_confidence'.
        
    Returns:
        DataFrame: Top 10 ranked tracks.
    """
    if 'final_label' not in df.columns or 'model_confidence' not in df.columns:
        print("[DEBUG Ranking] Required columns missing.")
        return pd.DataFrame()
        
    # Filter rows that were classified cleanly as a High Potential Track - exact match
    hidden_gems_df = df[df['final_label'] == "High Potential Track"].copy()
    print(f"[DEBUG Ranking] High Potential tracks found: {len(hidden_gems_df)}")
    
    if hidden_gems_df.empty:
        return hidden_gems_df
        
    # Sort by model_confidence (descending)
    hidden_gems_df = hidden_gems_df.sort_values(by='model_confidence', ascending=False)
    
    # Limit to top 10 rows
    top_gems_df = hidden_gems_df.head(10).copy()

    
    # Assign 'rank' starting from 1
    top_gems_df.insert(0, 'rank', range(1, len(top_gems_df) + 1))
    
    return top_gems_df
