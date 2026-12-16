# Purpose: Inspect the confusion matrix, class metrics, and error profiles for the selected LDA and Bayes model.
# Generative AI disclosure: ChatGPT/Codex assisted with project code review,
# evaluation scaffolding, result interpretation, and documentation.

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from Experiments import run_pipeline
from Main import bayes_fit, bayes_scores, class_labels, original_data, class_column

order = ['Low', 'Moderate', 'High']
# X_tr, y_tr, X_val, y_val, X_te, y_te, test_index, _ = run_pipeline(0)['LDA']
X_tr, y_tr, X_val, y_val, X_te, y_te, test_index, _ = run_pipeline(0, 8)['LDA']
means, covs, priors = bayes_fit(X_tr, y_tr)
y_pred = class_labels[np.argmax(bayes_scores(X_te, means, covs, priors), axis=1)]

print('Confusion matrix:')
print(confusion_matrix(y_te, y_pred, labels=order))
print(classification_report(y_te, y_pred, labels=order, digits=3))

rows = original_data.loc[test_index].copy()
rows['wrong'] = y_pred != y_te
num = [c for c in rows.select_dtypes('number').columns if c != original_data.columns[0]]
print(rows.groupby([class_column, 'wrong'])[num].mean().round(2).T)