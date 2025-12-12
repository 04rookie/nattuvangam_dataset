import pandas as pd
import numpy as np
import click
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, confusion_matrix
from xgboost import XGBClassifier
from sktime.transformations.panel.rocket import Rocket
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from tqdm import tqdm

# --- Helper Functions ---

def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    """Generates and saves a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Confusion Matrix saved to {filename}")
    plt.close()

def load_mfcc_sequences(df):
    mfcc_sequences = []
    print("Loading MFCC sequences...")
    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Loading NPY"):
        path = row['full_mfcc_path']
        try:
            if path and os.path.exists(path):
                mfcc_data_orig = np.load(path)
                if mfcc_data_orig.shape[1] > 0:
                    mfcc_sequences.append(mfcc_data_orig.T)
                else:
                    mfcc_sequences.append(None)
            else:
                mfcc_sequences.append(None)
        except Exception:
            mfcc_sequences.append(None)
    
    valid_indices = [i for i, seq in enumerate(mfcc_sequences) if seq is not None]
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    sequences_valid = [mfcc_sequences[i] for i in valid_indices]
    
    if len(sequences_valid) == 0: return np.array([]), df_valid
    
    max_len = max(len(seq[0]) for seq in sequences_valid)
    n_channels = sequences_valid[0].shape[0]
    X_padded = np.zeros((len(sequences_valid), n_channels, max_len))
    for i, seq in enumerate(sequences_valid):
        X_padded[i, :, :seq.shape[1]] = seq 
    return X_padded, df_valid

def load_and_filter_data(input_path, class_1, class_2):
    print(f"Loading data from '{input_path}'...")
    try:
        df = pd.read_parquet(input_path)
        if 'tala_sapta' in df.columns: df['tala_sapta'] = df['tala_sapta'].replace('ata', 'Ata')
        classes_to_keep = [class_1, class_2]
        df_filtered = df[df['tala_sapta'].isin(classes_to_keep)].copy()
        counts = df_filtered['tala_sapta'].value_counts()
        print(f"Found {len(df_filtered)} records. Distribution:\n{counts}")
        if len(counts) < 2: return None
        return df_filtered
    except FileNotFoundError: return None

# --- Main Execution ---

@click.command()
@click.option('--c1', required=True, help='Class 1')
@click.option('--c2', required=True, help='Class 2')
def main(c1, c2):
    INPUT_FILE = "cleaned_audio_features.parquet"
    print(f"--- Final Report Generation: {c1} vs {c2} ---")
    
    df = load_and_filter_data(INPUT_FILE, c1, c2)
    if df is None: return

    X, df_filtered = load_mfcc_sequences(df)
    if X.size == 0: return

    y = df_filtered['tala_sapta'].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    all_y_true = []
    all_y_pred = []
    
    print("Running Cross-Validation...")
    for i, (train_idx, test_idx) in enumerate(tqdm(skf.split(X, y_enc), total=5)):
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y_enc[train_idx], y_enc[test_idx]
        
        # ROCKET
        rocket = Rocket(n_jobs=-1, random_state=42)
        X_train_feats = rocket.fit_transform(X_train_raw)
        X_test_feats = rocket.transform(X_test_raw)
        
        # Hybrid Sampling
        try:
            rus = RandomUnderSampler(sampling_strategy=0.3, random_state=42)
            X_rus, y_rus = rus.fit_resample(X_train_feats, y_train)
            
            # Dynamic k_neighbors based on available samples
            n_minority = len(y_rus[y_rus==1]) if len(y_rus[y_rus==1]) < len(y_rus[y_rus==0]) else len(y_rus[y_rus==0])
            k = min(2, n_minority - 1) if n_minority > 1 else 1
            
            smote = SMOTE(sampling_strategy=1.0, random_state=42, k_neighbors=k)
            X_train_bal, y_train_bal = smote.fit_resample(X_rus, y_rus)
        except:
            X_train_bal, y_train_bal = X_train_feats, y_train

        # XGBoost
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_bal)
        X_test_scaled = scaler.transform(X_test_feats)
        
        xgb = XGBClassifier(n_estimators=100, max_depth=4, n_jobs=-1, random_state=42)
        xgb.fit(X_train_scaled, y_train_bal)
        y_pred = xgb.predict(X_test_scaled)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

    if len(all_y_true) > 0:
        print("\n=== FINAL REPORT ===")
        final_y_true_names = le.inverse_transform(all_y_true)
        final_y_pred_names = le.inverse_transform(all_y_pred)
        
        # 1. Text Report
        report_dict = classification_report(final_y_true_names, final_y_pred_names, output_dict=True)
        w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(final_y_true_names, final_y_pred_names, average='weighted')
        acc = accuracy_score(final_y_true_names, final_y_pred_names)

        print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1-score':<10}")
        class_names = [k for k in report_dict.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        for cls_name in class_names:
            m = report_dict[cls_name]
            print(f"{cls_name:<15} {m['precision']:.2f}       {m['recall']:.2f}       {m['f1-score']:.2f}")
        print(f"Accuracy        {acc:.2f} (Weighted: P={w_prec:.2f}, R={w_rec:.2f}, F1={w_f1:.2f})")
        
        # 2. Plot Confusion Matrix 

        # This will save a file like 'confusion_matrix_Eka_vs_Ata.png'
        classes = le.inverse_transform(np.unique(all_y_true))
        plot_confusion_matrix(final_y_true_names, final_y_pred_names, classes, 
                              f'Confusion Matrix: {c1} vs {c2}', 
                              f'confusion_matrix_{c1}_vs_{c2}.png')

if __name__ == "__main__":
    main()