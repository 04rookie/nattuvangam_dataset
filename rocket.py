import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import click
import re
import torch
from transformers import AutoProcessor, AutoModel
import librosa
from tqdm import tqdm
import joblib # Using joblib for easier saving/loading of features

# --- Feature File Paths ---
EMBEDDINGS_PATH = "music_embeddings_clap.joblib"
MFCC_FEATURES_PATH = "mfcc_stats_features.joblib"
FILTERED_DF_PATH = "filtered_dataframe.parquet"

# --- Helper Functions ---

def load_and_filter_data(input_path, classes_to_keep):
    """Loads the cleaned parquet file and filters for specified classes."""
    print(f"Loading data from '{input_path}'...")
    try:
        df = pd.read_parquet(input_path)
        print(f"Loaded {len(df)} records.")
        df_filtered = df[df['tala_sapta'].isin(classes_to_keep)].copy()
        print(f"Filtered down to {len(df_filtered)} records for classes: {classes_to_keep}")
        # Drop rows where essential paths might be missing early
        df_filtered.dropna(subset=['full_mfcc_path', 'wav_path'], inplace=True)
        print(f"Kept {len(df_filtered)} records after initial NaN drop.")
        return df_filtered
    except FileNotFoundError:
        print(f"Error: Input file not found at '{input_path}'")
        return None

def get_group_id(row):
    """Extracts a group identifier based on file path and naming conventions."""
    filename = row['filename']
    wav_path = row['wav_path']
    if 'chunked_audio_hg' in wav_path:
        match = re.match(r'^[a-zA-Z]+', filename)
        if match: return match.group(0)
    return filename.split('_chunk')[0]

def create_mfcc_features(df):
    """Loads MFCC npy files and creates statistical features."""
    print("Engineering global MFCC features (mean and std)...")
    features = []
    failed_indices = []
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Creating MFCC Features"):
        mfcc_path = row['full_mfcc_path']
        mfcc_features = {}
        try:
            if mfcc_path and os.path.exists(mfcc_path):
                mfcc_data = np.load(mfcc_path)
                if mfcc_data.size > 0 and mfcc_data.shape[1] > 0:
                    mfcc_features.update({f'mfcc_mean_{i}': v for i, v in enumerate(np.mean(mfcc_data, axis=1))})
                    mfcc_features.update({f'mfcc_std_{i}': v for i, v in enumerate(np.std(mfcc_data, axis=1))})
                    # Check for NaN/Inf in calculated features
                    if np.isnan(list(mfcc_features.values())).any() or np.isinf(list(mfcc_features.values())).any():
                         print(f"NaN/Inf detected in MFCC stats for {mfcc_path}, replacing with 0.")
                         mfcc_features = {k: 0 for k in mfcc_features} # Fallback to zeros
                         failed_indices.append(index)
                else: # Handle empty arrays
                    num_mfcc_coeffs = 13
                    mfcc_features.update({f'mfcc_mean_{i}': 0 for i in range(num_mfcc_coeffs)})
                    mfcc_features.update({f'mfcc_std_{i}': 0 for i in range(num_mfcc_coeffs)})
                    failed_indices.append(index)
            else: # Handle missing files
                num_mfcc_coeffs = 13
                mfcc_features.update({f'mfcc_mean_{i}': 0 for i in range(num_mfcc_coeffs)})
                mfcc_features.update({f'mfcc_std_{i}': 0 for i in range(num_mfcc_coeffs)})
                failed_indices.append(index)
        except Exception as e:
            print(f"Warning: Could not process {mfcc_path}. Error: {e}. Providing zeros.")
            num_mfcc_coeffs = 13
            mfcc_features.update({f'mfcc_mean_{i}': 0 for i in range(num_mfcc_coeffs)})
            mfcc_features.update({f'mfcc_std_{i}': 0 for i in range(num_mfcc_coeffs)})
            failed_indices.append(index)
        features.append(mfcc_features)
    
    feature_df = pd.DataFrame(features, index=df.index)
    print(f"MFCC feature generation complete. {len(failed_indices)} issues encountered (filled with zeros).")
    return feature_df

def generate_audio_embeddings(df, model_id="laion/clap-htsat-unfused"):
    """Generates audio embeddings for each wav file."""
    print(f"Loading pre-trained MUSIC model: {model_id}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    target_sr = processor.feature_extractor.sampling_rate
    embeddings = []
    failed_indices = []
    print("Generating music embeddings...")
    for index, wav_path in tqdm(df['wav_path'].items(), total=df.shape[0], desc="Processing Audio"):
        try:
            if not wav_path or not os.path.exists(wav_path):
                embeddings.append(None); failed_indices.append(index); continue
            audio, sr = librosa.load(wav_path, sr=target_sr)
            if audio.size == 0: # Handle empty audio files
                 embeddings.append(None); failed_indices.append(index); continue
            inputs = processor(audios=audio, return_tensors="pt").to(device)
            with torch.no_grad(): outputs = model.get_audio_features(**inputs)
            embedding = outputs.squeeze().cpu().numpy()
            if np.isnan(embedding).any() or np.isinf(embedding).any(): # Check for NaN/Inf
                print(f"NaN/Inf detected in embedding for {wav_path}, replacing with 0.")
                embedding = np.nan_to_num(embedding) # Replace NaN/Inf with 0
                failed_indices.append(index)
            embeddings.append(embedding)
        except Exception as e:
            print(f"Error processing {wav_path}: {e}. Skipping."); embeddings.append(None); failed_indices.append(index)
            
    embedding_df = pd.DataFrame(embeddings, index=df.index)
    # Drop rows where embedding failed completely (all None) before returning
    embedding_df.dropna(how='all', inplace=True) 
    print(f"Embedding generation complete. {len(failed_indices)} issues encountered.")
    return embedding_df

def run_single_split(X_combined, y_target, groups, random_state, le):
    """Performs a single train/test split, trains, evaluates, and plots CM."""
    
    y_enc = le.transform(y_target) # Use pre-fitted encoder
    class_names = le.classes_

    print(f"\n--- Running split for random_state = {random_state} ---")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_idx, test_idx = next(gss.split(X_combined, y_enc, groups=groups))
    
    X_train, X_test = X_combined.iloc[train_idx], X_combined.iloc[test_idx]
    y_train, y_test = y_enc[train_idx], y_enc[test_idx]

    # Simple scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    f1_scores_per_class = f1_score(y_test, y_pred, average=None, labels=le.transform(class_names))
    f1_eka_index = np.where(class_names == 'Eka')[0][0]
    f1_eka = f1_scores_per_class[f1_eka_index]
    
    cm = confusion_matrix(y_test, y_pred, labels=le.transform(class_names))

    print(f"\n--- Results for random_state = {random_state} ---")
    print(f"Test Set Size: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 (Weighted): {f1_weighted:.4f}")
    print(f"F1 (Eka): {f1_eka:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=le.transform(class_names), target_names=class_names))

    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show() 

    # Return test data for t-SNE
    return X_test_scaled, y_test 

def plot_tsne_specific(X_test_scaled, y_test, le, random_state_split):
    """Generates and plots t-SNE visualization for a specific test set."""
    print(f"\n--- Generating t-SNE plot for random_state = {random_state_split} ---")
    class_names = le.classes_

    print("Running t-SNE on test set features (this may take a moment)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_test_scaled)-1), n_iter=1000, n_jobs=-1)
    X_test_tsne = tsne.fit_transform(X_test_scaled)
    
    df_tsne = pd.DataFrame(X_test_tsne, columns=['tsne1', 'tsne2'])
    df_tsne['true_label'] = le.inverse_transform(y_test)
    
    plt.figure(figsize=(12, 10))
    sns.scatterplot(
        x='tsne1', y='tsne2',
        hue='true_label',
        data=df_tsne,
        alpha=0.8
    )
    plt.title(f't-SNE Visualization of Test Set Features')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.legend(title='True Label')
    plt.grid(True)
    plt.show()


@click.command()
@click.option('--force-regenerate', is_flag=True, default=False, help='Force regeneration of features even if files exist.')
@click.option('--random-state', 'target_random_state', type=int, default=62, help='Specify the random state for the split.')
def main(force_regenerate, target_random_state):
    """
    Main function to run stability test for a specific random split.
    """
    INPUT_FILE = "cleaned_audio_features.parquet"
    CLASSES = ["Triputa", "Eka"]

    df = load_and_filter_data(INPUT_FILE, CLASSES)
    if df is None or df.empty: return

    # --- Load or Generate Features ---
    if not force_regenerate and os.path.exists(EMBEDDINGS_PATH) and os.path.exists(MFCC_FEATURES_PATH) and os.path.exists(FILTERED_DF_PATH):
        print("Loading pre-generated features and filtered dataframe...")
        X_embeddings = joblib.load(EMBEDDINGS_PATH)
        X_mfcc = joblib.load(MFCC_FEATURES_PATH)
        df_filtered = pd.read_parquet(FILTERED_DF_PATH)
        print("Features and dataframe loaded.")
        # Ensure indices align
        if not X_embeddings.index.equals(df_filtered.index) or not X_mfcc.index.equals(df_filtered.index):
             print("Index mismatch detected after loading features. Realigning...")
             X_embeddings = X_embeddings.reindex(df_filtered.index)
             X_mfcc = X_mfcc.reindex(df_filtered.index)
             original_len = len(df_filtered)
             valid_indices = df_filtered.index.intersection(X_embeddings.dropna(how='all').index).intersection(X_mfcc.dropna(how='all').index)
             df_filtered = df_filtered.loc[valid_indices]
             X_embeddings = X_embeddings.loc[valid_indices]
             X_mfcc = X_mfcc.loc[valid_indices]
             if len(df_filtered) < original_len: print(f"Dropped {original_len - len(df_filtered)} rows due to alignment issues.")
             
    else:
        print("Generating features...")
        X_embeddings = generate_audio_embeddings(df)
        df_filtered = df.loc[X_embeddings.index].copy() 
        X_mfcc = create_mfcc_features(df_filtered)
        final_valid_indices = X_embeddings.index.intersection(X_mfcc.index)
        X_embeddings = X_embeddings.loc[final_valid_indices]
        X_mfcc = X_mfcc.loc[final_valid_indices]
        df_filtered = df_filtered.loc[final_valid_indices]

        print("Saving generated features and filtered dataframe...")
        joblib.dump(X_embeddings, EMBEDDINGS_PATH)
        joblib.dump(X_mfcc, MFCC_FEATURES_PATH)
        df_filtered.to_parquet(FILTERED_DF_PATH)
        print("Features and dataframe saved.")

    if df_filtered.empty or X_embeddings.empty or X_mfcc.empty:
        print("Feature generation resulted in empty data. Aborting.")
        return

    # Combine features
    print("Combining features...")
    X_combined = pd.concat([X_embeddings, X_mfcc], axis=1)
    X_combined.columns = X_combined.columns.astype(str) 

    y_target = df_filtered['tala_sapta']
    groups = df_filtered.apply(get_group_id, axis=1)

    # Pre-fit LabelEncoder
    le = LabelEncoder()
    le.fit(y_target)

    # --- Run Single Split ---
    try:
        # Run the split and get the test set data back for t-SNE
        X_test_data, y_test_data = run_single_split(X_combined, y_target, groups, target_random_state, le)
        
        # Generate t-SNE plot for this specific test set
        plot_tsne_specific(X_test_data, y_test_data, le, target_random_state)
        
    except Exception as e:
        print(f"\n!!! Error during split {target_random_state}: {e} !!!")

    print("\n\n--- Analysis Complete for Specified Split ---")


if __name__ == "__main__":
    main()

