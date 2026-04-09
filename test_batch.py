import pandas as pd
from services.batch_predictor import process_batch
import os

# Create a dummy df
df = pd.read_csv("spotify.csv")
success, result = process_batch(df)

if success:
    print("Batch process successful!")
    print(result[['track_name', 'model_prediction', 'model_confidence', 'final_label']].head())
else:
    print(f"Batch process failed: {result}")
