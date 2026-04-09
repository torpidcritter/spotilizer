import pandas as pd
from services.batch_predictor import process_batch
from services.filter_engine import apply_filters_and_sort
from services.discovery_engine import discover_tracks

# Simulate a 200-row CSV by replicating
df = pd.read_csv('spotify.csv')
df = pd.concat([df]*20, ignore_index=True)
print(f'=== 1. After read_csv: {len(df)} rows ===')
print(f'Columns: {df.columns.tolist()}')

for c in ['danceability','energy','acousticness','valence','tempo','popularity',
          'speechiness','instrumentalness','liveness','loudness']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
df.dropna(subset=['danceability','energy','popularity'], inplace=True)
print(f'After dropna: {len(df)} rows')

success, df_proc = process_batch(df)
print(f'\n=== 2. After batch_predictor: success={success}, rows={len(df_proc)} ===')
print(f'Label distribution: {df_proc["final_label"].value_counts().to_dict()}')
print(f'model_confidence min={df_proc["model_confidence"].min():.3f}  max={df_proc["model_confidence"].max():.3f}  mean={df_proc["model_confidence"].mean():.3f}')
print(f'popularity min={df_proc["popularity"].min()}  max={df_proc["popularity"].max()}')

print('\n=== 3. Filter engine with all-zero sliders ===')
filters_dict = {
    'min_danceability': 0.0,
    'min_energy': 0.0,
    'min_acousticness': 0.0,
    'min_valence': 0.0,
    'min_tempo': 0.0,
    'min_popularity': 0.0,
    'sort_by': 'popularity',
    'sort_order': 'descending'
}
res = apply_filters_and_sort(df_proc, filters_dict)
print(f'Result rows: {len(res)}')

print('\n=== 4. Discovery engine with default UI values ===')
prefs = {'classification': 'High Potential Track', 'min_confidence': 0.5, 'max_popularity': 75}

tmp = df_proc.copy()
print(f'  Start: {len(tmp)} rows')
label_filtered = tmp[tmp['final_label'] == 'High Potential Track']
print(f'  After label==High Potential Track: {len(label_filtered)} rows')
conf_filtered = label_filtered[label_filtered['model_confidence'] >= 0.5]
print(f'  After conf>=0.5: {len(conf_filtered)} rows')
pop_filtered = conf_filtered[conf_filtered['popularity'] <= 75]
print(f'  After popularity<=75: {len(pop_filtered)} rows')

disc = discover_tracks(df_proc, prefs)
print(f'  discover_tracks() result: {len(disc)} rows')
