import pandas as pd
import numpy as np
import time
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

from mlxtend.feature_selection import SequentialFeatureSelector as SFS_selector

from pyswarms.discrete import BinaryPSO

warnings.filterwarnings('ignore')
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'diabetes_data_upload.csv')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_figures')

def banner(step, title):
    print("\n" + "=" * 70)
    print(f"  STEP {step}: {title}")
    print("=" * 70)

def evaluate_model(clf, X_tr, y_tr, X_te, y_te, cv_folds=10):
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    t0 = time.time()
    cv_scores = cross_val_score(clf, X_tr, y_tr, cv=skf, scoring='accuracy', n_jobs=-1)
    clf.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    y_pred = clf.predict(X_te)
    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, average='weighted')
    rec  = recall_score(y_te, y_pred, average='weighted')
    f1   = f1_score(y_te, y_pred, average='weighted')
    return {
        'cv_acc_mean': cv_scores.mean(),
        'cv_acc_std': cv_scores.std(),
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'time': elapsed,
        'y_pred': y_pred,
        'cv_scores': cv_scores
    }

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close(fig)
    print(f"  -> Saved: {filename}")

def print_metrics(res, n_features=None):
    print(f"  Jumlah Fitur       : {n_features if n_features else 'All'}")
    print(f"  CV Accuracy (mean) : {res['cv_acc_mean']:.4f} (+/- {res['cv_acc_std']:.4f})")
    print(f"  Test Accuracy      : {res['accuracy']:.4f}")
    print(f"  Precision          : {res['precision']:.4f}")
    print(f"  Recall             : {res['recall']:.4f}")
    print(f"  F1-Score           : {res['f1']:.4f}")
    print(f"  Waktu Komputasi    : {res['time']:.2f} detik")

# ======================================================================
#  STEP 1: DATA PREPARATION & PREPROCESSING
# ======================================================================
banner(1, "DATA PREPARATION & PREPROCESSING")

df = pd.read_csv(DATASET_PATH)
print(f"  Dataset loaded: {df.shape[0]} baris, {df.shape[1]} kolom")
print(f"  Missing values : {df.isnull().sum().sum()}")
print(f"  Kolom          : {list(df.columns)}")

le_dict = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
        print(f"  Encoded '{col}': {list(le.classes_)}")

feature_names = [c for c in df.columns if c != 'class']
X = df[feature_names].values.astype(float)
y = df['class'].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train set: {X_train.shape[0]} samples")
print(f"  Test set : {X_test.shape[0]} samples")
print(f"  Train class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"  Test class distribution : {dict(zip(*np.unique(y_test, return_counts=True)))}")

# ======================================================================
#  STEP 2: EDA & VISUALISASI
# ======================================================================
banner(2, "EDA & VISUALISASI")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"  Output directory: {OUTPUT_DIR}")

df_raw = pd.read_csv(DATASET_PATH)

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(x='class', data=df_raw, palette='viridis', ax=ax)
ax.set_title('Distribusi Kelas (Positive / Negative)')
ax.set_xlabel('Class')
ax.set_ylabel('Count')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'distribusi_kelas.png'), dpi=150)
plt.close(fig)
print("  -> Saved: distribusi_kelas.png")

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(x='Gender', data=df_raw, palette='Set2', ax=ax)
ax.set_title('Distribusi Gender')
ax.set_xlabel('Gender')
ax.set_ylabel('Count')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'distribusi_gender.png'), dpi=150)
plt.close(fig)
print("  -> Saved: distribusi_gender.png")

fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(df_raw['Age'], bins=20, kde=True, color='steelblue', ax=ax)
ax.set_title('Distribusi Usia (Age)')
ax.set_xlabel('Age')
ax.set_ylabel('Frequency')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'distribusi_usia.png'), dpi=150)
plt.close(fig)
print("  -> Saved: distribusi_usia.png")

symptoms = ['Polyuria', 'Polydipsia', 'sudden weight loss', 'weakness', 'Alopecia']
fig, axes = plt.subplots(1, len(symptoms), figsize=(18, 4), sharey=True)
for i, sym in enumerate(symptoms):
    sns.countplot(x=sym, hue='class', data=df_raw, palette='coolwarm', ax=axes[i])
    axes[i].set_title(sym)
    axes[i].set_xlabel('')
    if i > 0:
        axes[i].get_legend().remove()
plt.suptitle('Distribusi Gejala Utama berdasarkan Kelas', fontsize=13, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'distribusi_gejala_utama.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print("  -> Saved: distribusi_gejala_utama.png")

# ======================================================================
#  STEP 3: BASELINE MODEL (Random Forest — No Feature Selection)
# ======================================================================
banner(3, "BASELINE MODEL (Random Forest — No Feature Selection)")

rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
res_base = evaluate_model(rf_base, X_train, y_train, X_test, y_test, cv_folds=10)
print_metrics(res_base, n_features=X_train.shape[1])

print("\n  Classification Report (Test Set):")
print(classification_report(y_test, res_base['y_pred'], target_names=['Negative', 'Positive']))

plot_confusion_matrix(y_test, res_base['y_pred'],
                      'Confusion Matrix — Baseline RF', 'cm_baseline.png')

importances = rf_base.feature_importances_
idx_sorted = np.argsort(importances)[::-1]
print("  Feature Importance (Baseline):")
for rank, idx in enumerate(idx_sorted, 1):
    print(f"    {rank:2d}. {feature_names[idx]:25s} : {importances[idx]:.4f}")

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(importances)), importances[idx_sorted], color='teal', edgecolor='black')
ax.set_xticks(range(len(importances)))
ax.set_xticklabels([feature_names[i] for i in idx_sorted], rotation=45, ha='right')
ax.set_title('Feature Importance — Baseline Random Forest')
ax.set_ylabel('Importance')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'feature_importance_baseline.png'), dpi=150)
plt.close(fig)
print("  -> Saved: feature_importance_baseline.png")

# ======================================================================
#  STEP 4: FEATURE SELECTION — SFS (Sequential Forward Selection)
# ======================================================================
banner(4, "FEATURE SELECTION — SFS (Sequential Forward Selection)")

rf_sfs_est = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
sfs = SFS_selector(rf_sfs_est,
                   k_features='best',
                   forward=True,
                   floating=False,
                   scoring='accuracy',
                   cv=5,
                   n_jobs=-1,
                   verbose=0)

t0 = time.time()
sfs.fit(X_train, y_train)
sfs_time = time.time() - t0

sfs_feat_idx = list(sfs.k_feature_idx_)
sfs_feat_names = [feature_names[i] for i in sfs_feat_idx]
print(f"  Fitur terpilih ({len(sfs_feat_names)}): {sfs_feat_names}")
print(f"  Best SFS CV Score: {sfs.k_score_:.4f}")

rf_sfs_final = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
X_train_sfs = X_train[:, sfs_feat_idx]
X_test_sfs = X_test[:, sfs_feat_idx]
res_sfs = evaluate_model(rf_sfs_final, X_train_sfs, y_train, X_test_sfs, y_test, cv_folds=10)
res_sfs['time'] += sfs_time
print_metrics(res_sfs, n_features=len(sfs_feat_names))

plot_confusion_matrix(y_test, res_sfs['y_pred'],
                      'Confusion Matrix — SFS', 'cm_sfs.png')

sfs_metrics = sfs.get_metric_dict()
n_features_list = sorted(sfs_metrics.keys())
avg_scores = [sfs_metrics[k]['avg_score'] for k in n_features_list]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_features_list, avg_scores, marker='o', color='darkorange', linewidth=2)
ax.set_xlabel('Number of Features')
ax.set_ylabel('CV Accuracy')
ax.set_title('SFS — Convergence (CV Accuracy vs # Features)')
ax.grid(True, alpha=0.3)
best_k = sfs.k_feature_idx_
ax.axvline(x=len(best_k), color='red', linestyle='--', label=f'Best = {len(best_k)} features')
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'sfs_convergence.png'), dpi=150)
plt.close(fig)
print("  -> Saved: sfs_convergence.png")

# ======================================================================
#  STEP 5: FEATURE SELECTION — SBS (Sequential Backward Selection)
# ======================================================================
banner(5, "FEATURE SELECTION — SBS (Sequential Backward Selection)")

rf_sbs_est = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
sbs = SFS_selector(rf_sbs_est,
                   k_features='best',
                   forward=False,
                   floating=False,
                   scoring='accuracy',
                   cv=5,
                   n_jobs=-1,
                   verbose=0)

t0 = time.time()
sbs.fit(X_train, y_train)
sbs_time = time.time() - t0

sbs_feat_idx = list(sbs.k_feature_idx_)
sbs_feat_names = [feature_names[i] for i in sbs_feat_idx]
print(f"  Fitur dipertahankan ({len(sbs_feat_names)}): {sbs_feat_names}")
print(f"  Best SBS CV Score: {sbs.k_score_:.4f}")

rf_sbs_final = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
X_train_sbs = X_train[:, sbs_feat_idx]
X_test_sbs = X_test[:, sbs_feat_idx]
res_sbs = evaluate_model(rf_sbs_final, X_train_sbs, y_train, X_test_sbs, y_test, cv_folds=10)
res_sbs['time'] += sbs_time
print_metrics(res_sbs, n_features=len(sbs_feat_names))

plot_confusion_matrix(y_test, res_sbs['y_pred'],
                      'Confusion Matrix — SBS', 'cm_sbs.png')

sbs_metrics = sbs.get_metric_dict()
n_features_list_sbs = sorted(sbs_metrics.keys())
avg_scores_sbs = [sbs_metrics[k]['avg_score'] for k in n_features_list_sbs]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_features_list_sbs, avg_scores_sbs, marker='s', color='purple', linewidth=2)
ax.set_xlabel('Number of Features')
ax.set_ylabel('CV Accuracy')
ax.set_title('SBS — Convergence (CV Accuracy vs # Features)')
ax.grid(True, alpha=0.3)
ax.axvline(x=len(sbs_feat_idx), color='red', linestyle='--', label=f'Best = {len(sbs_feat_idx)} features')
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'sbs_convergence.png'), dpi=150)
plt.close(fig)
print("  -> Saved: sbs_convergence.png")

# ======================================================================
#  STEP 6: FEATURE SELECTION — PSO (Particle Swarm Optimization)
# ======================================================================
banner(6, "FEATURE SELECTION — PSO (Particle Swarm Optimization)")

X_train_np = X_train
X_test_np = X_test
y_train_np = y_train
y_test_np = y_test

def pso_fitness(particles, X_tr=X_train_np, y_tr=y_train_np):
    n_particles = particles.shape[0]
    costs = np.full(n_particles, 1.0)
    for i in range(n_particles):
        mask = particles[i].astype(bool)
        if np.sum(mask) == 0:
            costs[i] = 1.0
            continue
        X_sub = X_tr[:, mask]
        clf = RandomForestClassifier(n_estimators=30, random_state=42, n_jobs=-1)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cv_scores = cross_val_score(clf, X_sub, y_tr, cv=skf, scoring='accuracy', n_jobs=-1)
        costs[i] = 1.0 - cv_scores.mean()
    return costs

n_features_total = X_train_np.shape[1]
options = {'c1': 0.5, 'c2': 0.5, 'w': 0.9, 'k': 3, 'p': 2}

optimizer = BinaryPSO(n_particles=10,
                      dimensions=n_features_total,
                      options=options,
                      init_pos=None,
                      velocity_clamp=(-6, 6))

t0 = time.time()
cost, pos = optimizer.optimize(pso_fitness, iters=15, verbose=True)
pso_time = time.time() - t0

pso_mask = pos.astype(bool)
pso_feat_idx = list(np.where(pso_mask)[0])
pso_feat_names = [feature_names[i] for i in pso_feat_idx]
print(f"\n  Fitur terpilih PSO ({len(pso_feat_names)}): {pso_feat_names}")
print(f"  Best PSO cost (1-acc): {cost:.4f}")

rf_pso_final = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
X_train_pso = X_train[:, pso_feat_idx]
X_test_pso = X_test[:, pso_feat_idx]
res_pso = evaluate_model(rf_pso_final, X_train_pso, y_train, X_test_pso, y_test, cv_folds=10)
res_pso['time'] += pso_time
print_metrics(res_pso, n_features=len(pso_feat_names))

plot_confusion_matrix(y_test, res_pso['y_pred'],
                      'Confusion Matrix — PSO', 'cm_pso.png')

cost_history = optimizer.cost_history
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, len(cost_history) + 1), cost_history, marker='D', color='crimson', linewidth=2)
ax.set_xlabel('Iteration')
ax.set_ylabel('Cost (1 - Accuracy)')
ax.set_title('PSO — Cost History Convergence')
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'pso_convergence.png'), dpi=150)
plt.close(fig)
print("  -> Saved: pso_convergence.png")

# ======================================================================
#  STEP 7: PERBANDINGAN KESELURUHAN
# ======================================================================
banner(7, "PERBANDINGAN KESELURUHAN")

summary = {
    'Metode': ['Baseline (No FS)', 'SFS', 'SBS', 'PSO'],
    'Jumlah Fitur': [X_train.shape[1], len(sfs_feat_names), len(sbs_feat_names), len(pso_feat_names)],
    'CV Accuracy': [res_base['cv_acc_mean'], res_sfs['cv_acc_mean'], res_sbs['cv_acc_mean'], res_pso['cv_acc_mean']],
    'Test Accuracy': [res_base['accuracy'], res_sfs['accuracy'], res_sbs['accuracy'], res_pso['accuracy']],
    'Precision': [res_base['precision'], res_sfs['precision'], res_sbs['precision'], res_pso['precision']],
    'Recall': [res_base['recall'], res_sfs['recall'], res_sbs['recall'], res_pso['recall']],
    'F1-Score': [res_base['f1'], res_sfs['f1'], res_sbs['f1'], res_pso['f1']],
    'Waktu (s)': [res_base['time'], res_sfs['time'], res_sbs['time'], res_pso['time']],
}

df_summary = pd.DataFrame(summary)

for col in ['CV Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1-Score']:
    df_summary[col] = df_summary[col].map(lambda x: round(x, 4))
df_summary['Waktu (s)'] = df_summary['Waktu (s)'].map(lambda x: round(x, 2))

print("\n  TABEL RINGKASAN EVALUASI")
print("  " + "-" * 96)
header = f"  {'Metode':<20} {'Fitur':>5} {'CV Acc':>8} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Time(s)':>8}"
print(header)
print("  " + "-" * 96)
for _, row in df_summary.iterrows():
    print(f"  {row['Metode']:<20} {row['Jumlah Fitur']:>5} {row['CV Accuracy']:>8.4f} "
          f"{row['Test Accuracy']:>8.4f} {row['Precision']:>8.4f} {row['Recall']:>8.4f} "
          f"{row['F1-Score']:>8.4f} {row['Waktu (s)']:>8.2f}")
print("  " + "-" * 96)

csv_path = os.path.join(OUTPUT_DIR, 'tabel_hasil.csv')
df_summary.to_csv(csv_path, index=False)
print(f"\n  -> Saved: tabel_hasil.csv ({csv_path})")

methods = df_summary['Metode']
x_pos = np.arange(len(methods))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].bar(x_pos, df_summary['Jumlah Fitur'], color=['#2196F3', '#FF9800', '#9C27B0', '#F44336'],
            edgecolor='black')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(methods, rotation=20, ha='right')
axes[0].set_title('Jumlah Fitur Terpilih')
axes[0].set_ylabel('Jumlah Fitur')
for i, v in enumerate(df_summary['Jumlah Fitur']):
    axes[0].text(i, v + 0.2, str(v), ha='center', fontweight='bold')

axes[1].bar(x_pos, df_summary['CV Accuracy'], color=['#2196F3', '#FF9800', '#9C27B0', '#F44336'],
            edgecolor='black')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(methods, rotation=20, ha='right')
axes[1].set_title('CV Accuracy')
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim([0.8, 1.0])
for i, v in enumerate(df_summary['CV Accuracy']):
    axes[1].text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold', fontsize=9)

metrics_cols = ['Test Accuracy', 'Precision', 'Recall', 'F1-Score']
width = 0.18
colors = ['#2196F3', '#FF9800', '#9C27B0', '#F44336']
for j, col in enumerate(metrics_cols):
    offset = (j - 1.5) * width
    bars = axes[2].bar(x_pos + offset, df_summary[col], width, label=col,
                       color=colors[j], edgecolor='black', alpha=0.85)
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(methods, rotation=20, ha='right')
axes[2].set_title('Perbandingan Semua Metrik')
axes[2].set_ylabel('Score')
axes[2].set_ylim([0.8, 1.05])
axes[2].legend(fontsize=8, loc='lower right')

plt.suptitle('Perbandingan Metode Feature Selection pada Random Forest', fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, 'perbandingan_keseluruhan.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print("  -> Saved: perbandingan_keseluruhan.png")

print("\n" + "=" * 70)
print("  PIPELINE SELESAI — Semua output tersimpan di:")
print(f"  {OUTPUT_DIR}")
print("=" * 70)
