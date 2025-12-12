import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import click
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sktime.transformations.panel.rocket import Rocket
from tqdm import tqdm
# for the third reviewer.
# Reuse helper functions locally to keep it standalone
from experiment9 import load_mfcc_sequences, get_group_id

def load_all_data(input_path):
    print(f"Loading data from '{input_path}'...")
    try:
        df = pd.read_parquet(input_path)
        df = df[df['tala_sapta'] != 'Chapu']
        if 'tala_sapta' in df.columns:
             df['tala_sapta'] = df['tala_sapta'].replace('ata', 'Ata')
        return df
    except FileNotFoundError:
        return None

@click.command()
def main():
    INPUT_FILE = "cleaned_audio_features.parquet"
    
    # 1. Load EVERYTHING (All classes)
    df = load_all_data(INPUT_FILE)
    if df is None: return

    # Filter out classes with too few samples to visualize properly if you want
    # or keep them all. Let's keep them all to show the "Rare" ones.
    print(f"Total records: {len(df)}")
    print(df['tala_sapta'].value_counts())

    X, df_filtered = load_mfcc_sequences(df)
    y = df_filtered['tala_sapta'].values

    # 2. Extract Features using ROCKET
    # We use ROCKET to turn raw audio into "Rhythmic Features"
    # This represents the "General Knowledge" of the system
    print("Transforming audio into ROCKET features (this acts as the generalized embedding)...")
    rocket = Rocket(n_jobs=-1, random_state=42)
    X_rocket = rocket.fit_transform(X)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_rocket)

    # 3. Run t-SNE (Dimensionality Reduction)
    # This squashes the 10,000 ROCKET features down to 2D so we can see them
    print("Running t-SNE to visualize latent structure...")
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X_scaled)

    # 4. Plot
    print("Plotting...")
    plot_df = pd.DataFrame(X_embedded, columns=['x', 'y'])
    plot_df['Tala'] = y
    
    plt.figure(figsize=(12, 10))
    
    # We use a distinct color palette
    sns.scatterplot(
        data=plot_df,
        x='x',
        y='y',
        hue='Tala',
        style='Tala',
        s=100, # Marker size
        alpha=0.8,
        palette='bright' # Distinct colors
    )
    
    plt.title("Latent Rhythmic Structure: t-SNE Projection of ROCKET Features", fontsize=16)
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout()
    plt.show()
    
    print("Done! If distinct clusters appear for 'Ata' or 'Dhruva', you have proven Zero-Shot potential.")

if __name__ == "__main__":
    main()