def evaluate_hidden_gem(current_popularity, model_prediction, model_probability):
    """
    Evaluates song potential based on current popularity and predicted audio feature fit.
    
    Returns:
        tuple: (label, explanation)
    """
    if model_prediction == 1 and current_popularity < 50:
        return (
            "High Potential Track", 
            "The audio profile of this track matches patterns commonly observed in high-performing songs, while the current popularity score remains relatively low."
        )
    elif model_prediction == 1 and current_popularity >= 50:
        return (
            "Established Track", 
            "The audio profile matches high-performing criteria and aligns with its already high market popularity."
        )
    else:
        return (
            "Low Growth Potential", 
            "The audio metrics do not strongly correlate with typical high-popularity tracks in the current market environment."
        )
