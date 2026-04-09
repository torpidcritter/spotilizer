import pickle
import pandas as pd
import os

# Define the path to the model relative to this file's location
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_model.pkl")

def load_predictor_model():
    """Safely loads the pickled model."""
    if not os.path.exists(MODEL_PATH):
        # We don't raise error here, we return None and let the app handle it
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None

# Load the model directly when the module is initialized
_model = load_predictor_model()

def predict_popularity(danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo):
    """
    Predicts the popularity of a song based on 9 core audio features.
    
    Args:
        danceability (float)
        energy (float)
        loudness (float)
        speechiness (float)
        acousticness (float)
        instrumentalness (float)
        liveness (float)
        valence (float)
        tempo (float)
        
    Returns:
        tuple: (binary_prediction, probability_for_class_1)
    """
    if _model is None:
        raise ValueError("The machine learning model is not loaded correctly.")
        
    # Format the inputs exactly as the model expects
    features = [[
        danceability,
        energy,
        loudness,
        speechiness,
        acousticness,
        instrumentalness,
        liveness,
        valence,
        tempo
    ]]
    
    input_df = pd.DataFrame(features, columns=[
        'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
        'instrumentalness', 'liveness', 'valence', 'tempo'
    ])
    
    # Generate predict values
    prediction = _model.predict(input_df)[0]
    
    # Generate probabilities
    try:
        prob_array = _model.predict_proba(input_df)[0]
        # prob_array contains [probability_of_class_0, probability_of_class_1]
        prob_class_1 = float(prob_array[1]) 
    except Exception:
        prob_class_1 = None
        
    return int(prediction), prob_class_1
