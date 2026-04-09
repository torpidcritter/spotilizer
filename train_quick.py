import pandas as pd
from data_loader import load_data
from preprocess import preprocess_data
from model import perform_modeling

file_path = "spotify.csv"
data = load_data(file_path)
X, y = preprocess_data(data)
model = perform_modeling(X, y)
print("done!")
