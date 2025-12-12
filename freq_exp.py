import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split # Added train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier # Import XGBoost
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import click
import re
from tqdm import tqdm
from sktime.transformations.panel.rocket import Rocket # Import ROCKET
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- Helper Functions from Previous Experiments ---

def load_and_filter_data(input_path, classes_to_keep):
    """Loads the cleaned parquet file and filters for specified classes."""
    print(f"Loading data from '{input_path}'...")
    try:
        df = pd.read_parquet(input_path)
        print(f"Loaded {len(df)} records.")
        df_filtered = df[df['tala_sapta'].isin(classes_to_keep)].copy()
        print(f"Filtered down to {len(df_filtered)} records for classes: {classes_to_keep}")
        return df_filtered
    except FileNotFoundError:
        print(f"Error: Input file not found at '{input_path}'")
        return None

def get_group_id(row):
    """
    Extracts a group identifier from the filename with conditional logic.
    - For files in 'chunked_audio_hg', it uses the initial alphabetic prefix.
    - For all other files, it uses the part of the filename before '_chunk'.
    """
    filename = row['filename']
    wav_path = row['wav_path']
    if 'chunked_audio_hg' in wav_path:
        match = re.match(r'^[a-zA-Z]+', filename)
        if match:
            return match.group(0)
    return filename.split('_chunk')[0]

def load_mfcc_sequences(df):
    """
    Loads raw MFCC sequences from .npy files.
    Prepares the data for ROCKET.
    """
    print("Loading raw MFCC sequences...")
    mfcc_sequences = []
    
    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Loading MFCCs"):
        path = row['full_mfcc_path']
        try:
            if path and os.path.exists(path):
                mfcc_data_orig = np.load(path)
                
                if mfcc_data_orig.shape[1] > 0:
                    mfcc_data = mfcc_data_orig.T
                    if np.std(mfcc_data) > 1e-6:
                        mfcc_sequences.append(mfcc_data)
                    else:
                        mfcc_sequences.append(None)
                else:
                    mfcc_sequences.append(None)
            else:
                mfcc_sequences.append(None)
        except Exception as e:
            print(f"Warning: Could not load {path}. Error: {e}. Appending None.")
            mfcc_sequences.append(None)
    
    valid_indices = [i for i, seq in enumerate(mfcc_sequences) if seq is not None]
    if len(valid_indices) < len(df):
        print(f"Warning: Dropped {len(df) - len(valid_indices)} total samples due to loading errors or empty/constant arrays.")
    
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    sequences_valid = [mfcc_sequences[i] for i in valid_indices]
    
    max_len = max(len(seq) for seq in sequences_valid)
    print(f"Padding all sequences to max length: {max_len}")
    
    n_channels = sequences_valid[0].shape[1]
    X_padded = np.zeros((len(sequences_valid), n_channels, max_len))
    
    for i, seq in enumerate(sequences_valid):
        seq_len = seq.shape[0]
        seq_transposed = seq.T
        X_padded[i, :, :seq_len] = seq_transposed
    
    print(f"Final data shape for ROCKET: {X_padded.shape}")
    
    return X_padded, df_valid

def train_and_evaluate_rocket(X, y, groups, r):
    """
    Trains and evaluates an XGBoost model using ROCKET features.
    """
    model_name = "ROCKET + XGBoost Model"
    print(f"\n--- Running Experiment for: {model_name} ---")

    # 1. Encode labels and split data
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = le.classes_
    
    print("Performing group-stratified split...")
    # r = 60
    print("R:", r)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=r)
    train_idx, test_idx = next(gss.split(X, y_enc, groups=groups))
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_enc[train_idx], y_enc[test_idx]
    
    # --- Calculate scale_pos_weight for XGBoost ---
    counts = np.bincount(y_train)
    label_eka = le.transform(['Eka'])[0]
    label_triputa = le.transform(['Triputa'])[0]
    
    if label_eka == 0 and label_triputa == 1:
        scale_pos_weight = counts[1] / counts[0] # (count of Triputa / count of Eka)
    else:
        scale_pos_weight = counts[0] / counts[1] # (count of Eka / count of Triputa)
        
    print(f"Calculated scale_pos_weight for imbalance: {scale_pos_weight:.2f}")

    # 2. Set up ROCKET pipeline
    print("Initializing ROCKET transformer...")
    rocket_transformer = Rocket(n_jobs=-1, random_state=42)
    
    classifier = XGBClassifier(
        n_estimators=200,
        random_state=42, 
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=10
    )
    
    pipeline = Pipeline([
        ('rocket', rocket_transformer),
        ('scaler', StandardScaler()),
        ('classifier', classifier)
    ])

    # 3. Train the model
    print("Training ROCKET + XGBoost pipeline...")
    
    X_train_main, X_val, y_train_main, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    # ROCKET transform the validation set separately for eval_set
    X_val_rocket = pipeline.named_steps['rocket'].fit_transform(X_val)
    X_val_scaled = pipeline.named_steps['scaler'].fit(X_val_rocket).transform(X_val_rocket)
    
    # Fit the pipeline, passing the pre-transformed eval_set to the classifier step
    pipeline.fit(X_train_main, y_train_main, 
                 classifier__eval_set=[(X_val_scaled, y_val)],
                 classifier__verbose=False)

    # 4. Evaluate the model
    print("\nEvaluating model on the test set...")
    y_pred = pipeline.predict(X_test)

    # 5. Report final performance
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n--- Final Model Evaluation on Test Set ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score (weighted): {f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

@click.command()
def main():
    """
    Main function to run the ROCKET + XGBoost classification experiment.
    """
    INPUT_FILE = "cleaned_audio_features.parquet"
    CLASSES = ["Triputa", "Eka"]

    df = load_and_filter_data(INPUT_FILE, CLASSES)
    if df is None: return

    # --- Feature Generation (Loading full sequences) ---
    X_sequences, df_filtered = load_mfcc_sequences(df)
    if X_sequences.size == 0:
        print("No valid MFCC sequences were loaded. Aborting.")
        return
        
    y_target = df_filtered['tala_sapta']
    groups = df_filtered.apply(get_group_id, axis=1)

    # --- Model Training and Evaluation ---
    
    train_and_evaluate_rocket(X_sequences, y_target, groups, 45)

if __name__ == "__main__":
    main()

