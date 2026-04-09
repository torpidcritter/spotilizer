import pandas as pd

def preprocess_data(data):
    """
    Cleans the Spotify dataset and prepares features and target.
    
    Parameters:
    data (pd.DataFrame): The raw Spotify dataset.
    
    Returns:
    tuple: (X, y) where X is the features and y is the target.
    """
    # 1. Handle missing values safely
    # For simplicity, we drop any rows with missing values
    data = data.dropna()
    
    # 2. Create the target column: is_popular
    # A song is popular (1) if popularity >= 70, otherwise (0)
    data['is_popular'] = (data['popularity'] >= 70).astype(int)
    
    # 3. Define target variable y and features X
    y = data['is_popular']
    
    # List of irrelevant text and target columns to remove
    cols_to_drop = [
        'track_id', 'track_name', 'artist_name', 'album_name', 
        'uri', 'url', 'id', 'popularity', 'is_popular',
        'key', 'mode', 'duration_ms'
    ]
    
    # 4. Remove irrelevant columns (only if they exist in the dataset)
    existing_cols_to_drop = [col for col in cols_to_drop if col in data.columns]
    X = data.drop(columns=existing_cols_to_drop)
    
    # 5. Keep only numerical audio feature columns
    # This also helps filtering out any unexpected text columns
    X = X.select_dtypes(include=['number'])
    
    return X, y
