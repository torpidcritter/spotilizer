import pandas as pd

def get_global_feature_importance(model):
    """
    Extracts global feature importance from the trained Random Forest model.
    """
    try:
        importances = model.feature_importances_
        features = [
            'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
            'instrumentalness', 'liveness', 'valence', 'tempo'
        ]
        
        importance_df = pd.DataFrame({
            'Feature': features,
            'Importance': importances
        })
        
        return importance_df.sort_values(by='Importance', ascending=False)
    except Exception:
        return None

def generate_explanation(final_label, current_popularity, model_confidence, feature_values=None):
    """
    Generates a short human-readable explanation message for a prediction outcome in a professional context.
    """
    conf_str = f"{model_confidence * 100:.1f}%" if model_confidence is not None else "Unknown"
    
    if "High Potential" in str(final_label):
        return f"At {conf_str} confidence, the model identifies significant auditory potential corresponding to established tracks. Given a current popularity index of {current_popularity}, this track represents a high-growth opportunity."
    elif "Established Track" in str(final_label):
        return f"At {conf_str} confidence, the model successfully maps these audio fundamentals to typical high-popularity profiles. This substantiates the existing popularity magnitude of {current_popularity}."
    else:
        return f"With a confidence of {conf_str}, the model indicates lower baseline probability for broad virality based strictly on audio topography. Combined with a current index of {current_popularity}, the track exhibits low growth potential."
