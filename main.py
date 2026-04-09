from data_loader import load_data
from preprocess import preprocess_data
from eda import perform_eda
from model import perform_modeling

def main():
    """
    Main entry point for the Spotlizer project.
    """
    file_path = "spotify.csv"
        
    # 1. Loading data
    print("--- 1. Loading Data ---")
    data = load_data(file_path)
    
    if data is not None:
        print(f"Dataset Loaded: {data.shape[0]} rows, {data.shape[1]} columns")
        
        # 2. Preprocessing data
        print("\n--- 2. Preprocessing Data ---")
        X, y = preprocess_data(data)
        
        print(f"Cleaned Dataset Shape (Features): {X.shape}")
        print(f"Cleaned Dataset Shape (Target): {y.shape}")
        
        # 3. Exploratory Data Analysis
        # We pass X, y, and the original data to EDA functions
        perform_eda(X, y, data)
        
        # 4. Building ML Model
        # We pass X and y to the model module
        perform_modeling(X, y)
        
        print("\nSpotlizer: Model Phase Successful!")
        print("Final reports and plots are available in the 'outputs' directory.")
    else:
        print("\nSpotlizer: Failed to load and process data.")

if __name__ == "__main__":
    main()
