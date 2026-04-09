import matplotlib
matplotlib.use('Agg') # Use non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create outputs directory if it doesn't exist
OUTPUT_DIR = "outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def plot_popularity_distribution(data):
    """
    Generates and saves a histogram of song popularity.
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(data['popularity'], kde=True, color='skyblue')
    plt.title('Distribution of Spotify Song Popularity')
    plt.xlabel('Popularity (0-100)')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(OUTPUT_DIR, 'popularity_histogram.png'))
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/popularity_histogram.png")

def plot_class_distribution(y):
    """
    Generates and saves a bar chart of the is_popular class distribution.
    """
    plt.figure(figsize=(8, 5))
    sns.countplot(x=y, palette='pastel')
    plt.title('Target Variable Distribution (is_popular)')
    plt.xlabel('Is Popular (0 = No, 1 = Yes)')
    plt.ylabel('Count')
    plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/class_distribution.png")

def plot_correlation_heatmap(X):
    """
    Generates and saves a correlation heatmap for numerical features.
    """
    plt.figure(figsize=(12, 10))
    correlation_matrix = X.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap of Audio Features')
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'))
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/correlation_heatmap.png")

def plot_audio_feature_boxplots(X):
    """
    Generates and saves boxplots for key audio features to show ranges and outliers.
    """
    # Selecting a subset of features that are on similar scales for better visualization
    # Most audio features are 0 to 1, but tempo and duration are much larger.
    features_subset = ['danceability', 'energy', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence']
    
    plt.figure(figsize=(15, 8))
    sns.boxplot(data=X[features_subset], palette='Set2')
    plt.title('Boxplot of Audio Features (0-1 Scale)')
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(OUTPUT_DIR, 'audio_features_boxplot.png'))
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/audio_features_boxplot.png")

def perform_eda(X, y, full_data):
    """
    Helper function to call all EDA visualizations.
    """
    print("\n--- 3. Generating EDA Plots ---")
    plot_popularity_distribution(full_data)
    plot_class_distribution(y)
    plot_correlation_heatmap(X)
    plot_audio_feature_boxplots(X)
    print("\nEDA completed. All plots are saved in the 'outputs' directory.")
