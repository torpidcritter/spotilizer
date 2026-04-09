import pandas as pd
import os

def load_data(file_path):
    """
    Loads the Spotify dataset from a CSV file.
    
    Parameters:
    file_path (str): The path to the CSV file.
    
    Returns:
    pd.DataFrame: The loaded dataset.
    """
    if not os.path.exists(file_path):
        print(f"Error: The file {file_path} was not found.")
        return None
    
    try:
        data = pd.read_csv(file_path)
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
