import pandas as pd
from services.predictor import predict_popularity
from services.hidden_gem_logic import evaluate_hidden_gem

def process_batch(df):
    """
    Validates the dataframe and runs the full Spotlizer hidden gem detection pipeline.
    
    Returns:
        tuple: (success (bool), processed_df (DataFrame) or error message (str))
    """
    from services.predictor import _model
    
    required_columns = [
        'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
        'instrumentalness', 'liveness', 'valence', 'tempo', 'popularity'
    ]
    
    # Normalize column names: lower case and strip whitespace
    df.columns = df.columns.str.strip().str.lower()
    print(f"[DEBUG Batch] Normalized columns: {df.columns.tolist()}")
    
    # Validate missing columns
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        return False, f"Missing required columns: {', '.join(missing_cols)}"
        
    if _model is None:
        return False, "Machine learning model not found. Please run 'main.py' to train the model first."

    # Copy dataframe to avoid mutating original
    df_processed = df.copy()
    
    # Select feature columns in the exact order the model expects
    features = [
        'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
        'instrumentalness', 'liveness', 'valence', 'tempo'
    ]
    
    # Ensure features are numeric
    for col in features:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
    
    # Drop rows with NaN features for prediction
    df_processed = df_processed.dropna(subset=features)
    print(f"[DEBUG Batch] Rows after numeric cleaning/dropna: {len(df_processed)}")

    X = df_processed[features]
    
    # Batch inference
    df_processed['model_prediction'] = _model.predict(X)
    
    # Batch probability
    try:
        probs = _model.predict_proba(X)
        # Assuming binary classification where index 1 is 'Popular'
        df_processed['model_confidence'] = probs[:, 1]
    except Exception as e:
        print(f"[DEBUG Batch] Prob prediction failed: {e}")
        df_processed['model_confidence'] = 0.0

    # Apply evaluation logic row-wise 
    results = df_processed.apply(
        lambda row: evaluate_hidden_gem(row['popularity'], row['model_prediction'], row['model_confidence']), 
        axis=1
    )
    
    df_processed['final_label'] = results.apply(lambda x: x[0])
    df_processed['explanation'] = results.apply(lambda x: x[1])
    
    print(f"[DEBUG Batch] Final processed rows: {len(df_processed)}")
    print(f"[DEBUG Batch] Labels generated: {df_processed['final_label'].value_counts().to_dict()}")
    
    return True, df_processed

