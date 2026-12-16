# Purpose: Compare validation macro F1 across selected-feature counts and save the trend table and plot.
# Generative AI disclosure: ChatGPT/Codex assisted with project code review,
# evaluation scaffolding, result interpretation, and documentation.

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from Experiments import run_pipeline
from Main import bayes_fit, bayes_scores, svm_fit, random_forest_fit, class_labels
from pathlib import Path

N_VALUES = [2, 4, 6, 8, 10, 12, 14, None]   # None = all features
SEEDS = range(5)                             # try range(2) first to check the runtime

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=class_labels, average='macro', zero_division=0)

def val_f1_scores(X_tr, y_tr, X_val, y_val):
    means, covs, priors = bayes_fit(X_tr, y_tr)
    bayes_pred = class_labels[np.argmax(bayes_scores(X_val, means, covs, priors), axis=1)]
    return {
        'Bayes': macro_f1(y_val, bayes_pred),
        'Linear SVM': macro_f1(y_val, svm_fit(X_tr, y_tr, 'linear').predict(X_val)),
        'Random Forest': macro_f1(y_val, random_forest_fit(X_tr, y_tr).predict(X_val)),
    }

rows = []
for n in N_VALUES:
    for seed in SEEDS:
        for set_name, (X_tr, y_tr, X_val, y_val, X_te, y_te, idx, sel) in run_pipeline(seed, n).items():
            for clf, f1 in val_f1_scores(X_tr, y_tr, X_val, y_val).items():
                rows.append({'n_features': len(sel), 'seed': seed, 'set': set_name, 'clf': clf, 'F1': f1})

output_dir = Path(__file__).resolve().parent / 'results'
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(rows)
df.to_csv(output_dir / 'trend_n_selected.csv', index=False)
g = df.groupby(['clf', 'set', 'n_features'])['F1'].agg(['mean', 'std']).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, clf in zip(axes, ['Bayes', 'Linear SVM', 'Random Forest']):
    for set_name, sub in g[g.clf == clf].groupby('set'):
        ax.errorbar(sub['n_features'], sub['mean'], yerr=sub['std'], marker='o', capsize=3, label=set_name)
    ax.set_title(clf)
    ax.set_xlabel('Number of selected features (top by Kruskal-Wallis H)')
    ax.grid(alpha=0.3)
axes[0].set_ylabel('Validation macro F1')
axes[0].legend(title='Feature set')
plt.tight_layout()
plt.savefig(output_dir / 'trend_n_selected.png', dpi=200, bbox_inches='tight')
plt.show()