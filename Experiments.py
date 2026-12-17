# Purpose: Run repeated stratified experiments and save validation and test metrics with summary statistics.
# Generative-AI disclosure: Claude (Anthropic) wrote evaluate() and reviewed the fit_and_score/summary scaffolding and run_pipeline(); the authors integrated, ran and adapted the code.

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from scipy.special import softmax
from scipy.stats import wilcoxon

from Main import (
    adaboost_fit,
    bayes_fit,
    bayes_scores,
    categorical_features,
    choose_k,
    class_column,
    class_labels,
    classes,
    decision_tree_fit,
    fisher_fit,
    fisher_scores,
    knn_fit,
    knn_scores,
    kruskal_wallis_test,
    minimum_distance_fit,
    minimum_distance_scores,
    original_data,
    random_forest_fit,
    raw_features,
    separation_values,
    svm_fit,
)


def evaluate(y_true, y_pred, scores, class_labels):
    """Macro one-vs-rest metrics. scores[:, k] is the score for class_labels[k]."""
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    total = cm.sum()
    sens, spec, prec, f1, aucs = [], [], [], [], []
    for k, c in enumerate(class_labels):
        TP = cm[k, k]
        FN = cm[k].sum() - TP
        FP = cm[:, k].sum() - TP
        TN = total - TP - FN - FP
        sens.append(TP / (TP + FN))
        spec.append(TN / (TN + FP))
        prec.append(TP / (TP + FP) if TP + FP > 0 else 0.0)
        f1.append(2 * TP / (2 * TP + FP + FN))
        aucs.append(roc_auc_score(np.asarray(y_true) == c, scores[:, k]))
    return {
        'Sensitivity': np.mean(sens),
        'Specificity': np.mean(spec),
        'Precision': np.mean(prec),
        'F1': np.mean(f1),
        'ROC-AUC': np.mean(aucs),
    }


def run_pipeline(seed, n_selected=8): # n_selected = None means all features and was the first experiment
    """Split -> encode -> select -> standardize -> PCA/LDA"""
    # Split the data into train, validation, and test sets
    data, remaining_data = train_test_split(
        original_data,
        train_size=separation_values[0],
        stratify=original_data[class_column],
        random_state=seed,
    )
    validation_data, test_data = train_test_split(
        remaining_data,
        test_size=separation_values[2] / (separation_values[1] + separation_values[2]),
        stratify=remaining_data[class_column],
        random_state=seed,
    )

    # Prepare and encode each split using categories observed in training.
    X_train = data[raw_features].copy()
    X_validation = validation_data[raw_features].copy()
    X_test = test_data[raw_features].copy()

    for feature in categorical_features:
        train_categories = sorted(
            X_train[feature].astype('string').fillna('Missing').unique()
        )
        for dataset in [X_train, X_validation, X_test]:
            dataset[feature] = pd.Categorical(
                dataset[feature].astype('string').fillna('Missing'),
                categories=train_categories,
            )

    X_train = pd.get_dummies(
        X_train,
        columns=list(categorical_features),
        dtype=float,
        drop_first=True,
    )
    X_validation = pd.get_dummies(
        X_validation,
        columns=list(categorical_features),
        dtype=float,
        drop_first=True,
    )
    X_test = pd.get_dummies(
        X_test,
        columns=list(categorical_features),
        dtype=float,
        drop_first=True,
    )

    X_validation = X_validation.reindex(columns=X_train.columns, fill_value=0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    y_train = data[class_column]
    y_validation = validation_data[class_column]
    y_test = test_data[class_column]

    # Select features using only this seed's training data.
    h_statistics = {
        feature: kruskal_wallis_test(X_train, y_train, feature)
        for feature in X_train.columns
    }
    sorted_features = sorted(
        h_statistics.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    selected_features = [
        feature for feature, _ in sorted_features[:n_selected]
    ]
    X_train = X_train[selected_features]
    X_validation = X_validation[selected_features]
    X_test = X_test[selected_features]

    y_train_array = y_train.to_numpy()
    y_validation_array = y_validation.to_numpy()
    y_test_array = y_test.to_numpy()

    # Standardize the features based on the training set
    training_means = X_train.mean()
    training_std = X_train.std(ddof=0).replace(0, 1)

    X_train_processed = ((X_train - training_means) / training_std).to_numpy()
    X_validation_processed = ((X_validation - training_means) / training_std).to_numpy()
    X_test_processed = ((X_test - training_means) / training_std).to_numpy()

    # PCA
    pca_mean = X_train_processed.mean(axis=0)
    X_train_centered = X_train_processed - pca_mean
    covariance_matrix = np.atleast_2d(np.cov(X_train_centered, rowvar=False))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    eigenvalues = np.maximum(eigenvalues, 0)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    n_components_pca = int(np.searchsorted(np.cumsum(eigenvalues[sorted_indices] / eigenvalues.sum()), 0.95) + 1)
    
    pca_components = eigenvectors[:, :n_components_pca]
    
    X_train_pca = X_train_centered @ pca_components
    X_validation_pca = (X_validation_processed - pca_mean) @ pca_components
    X_test_pca = (X_test_processed - pca_mean) @ pca_components

    # LDA
    lda = LinearDiscriminantAnalysis(n_components=min(len(classes) - 1, X_train_processed.shape[1]))
    X_train_lda = lda.fit_transform(X_train_processed, y_train_array)
    X_validation_lda = lda.transform(X_validation_processed)
    X_test_lda = lda.transform(X_test_processed)

    return {
        'Original': (X_train_processed, y_train_array, X_validation_processed, y_validation_array, X_test_processed, y_test_array, test_data.index, selected_features),
        'PCA': (X_train_pca, y_train_array, X_validation_pca, y_validation_array, X_test_pca, y_test_array, test_data.index, selected_features),
        'LDA': (X_train_lda, y_train_array, X_validation_lda, y_validation_array, X_test_lda, y_test_array, test_data.index, selected_features),
    }


def fit_and_score(X_tr, y_tr, X_val, y_val, X_te):
    """Returns {classifier_name: {'val': (y_pred, scores), 'test': (y_pred, scores)}}"""
    out = {}

    def from_scores(scores):
        return class_labels[np.argmax(scores, axis=1)], scores

    # Minimum Distance: the score function already gives the score matrix
    W, b = minimum_distance_fit(X_tr, y_tr)
    def md(X):
        return from_scores(minimum_distance_scores(X, W, b))
    out['Minimum Distance'] = {'val': md(X_val), 'test': md(X_te)}

    # Fisher LDA
    W, projected_means = fisher_fit(X_tr, y_tr)
    def fisher(X):
        return from_scores(fisher_scores(X, W, projected_means))
    out['Fisher LDA'] = {'val': fisher(X_val), 'test': fisher(X_te)}

    # Gaussian Bayes
    means, covariances, priors = bayes_fit(X_tr, y_tr)
    def bayes(X):
        s = bayes_scores(X, means, covariances, priors)
        return class_labels[np.argmax(s, axis=1)], softmax(s, axis=1)
    out['Bayes'] = {'val': bayes(X_val), 'test': bayes(X_te)}

    equal_priors = {c: 1 / len(class_labels) for c in class_labels}
    def bayes_eq(X):
        s = bayes_scores(X, means, covariances, equal_priors)
        return class_labels[np.argmax(s, axis=1)], softmax(s, axis=1)
    out['Bayes (equal priors)'] = {'val': bayes_eq(X_val), 'test': bayes_eq(X_te)}

    # Choose k using validation macro F1 only.
    best_k, _ = choose_k(X_tr, y_tr, X_val, y_val)
    knn_model = knn_fit(X_tr, y_tr, best_k)
    def knn(X):
        return from_scores(knn_scores(X, knn_model))
    out['kNN'] = {'val': knn(X_val), 'test': knn(X_te), 'k': best_k}

    # Linear SVM
    linear_svm = svm_fit(X_tr, y_tr, 'linear')
    def linear_svm_out(X):
        return linear_svm.predict(X), linear_svm.decision_function(X)
    out['Linear SVM'] = {
        'val': linear_svm_out(X_val),
        'test': linear_svm_out(X_te),
    }

    # RBF SVM: sklearn model, so predict + decision_function (3 columns, one per class)
    rbf_svm = svm_fit(X_tr, y_tr, 'rbf')
    def rbf_svm_out(X):
        return rbf_svm.predict(X), rbf_svm.decision_function(X)
    out['RBF SVM'] = {
        'val': rbf_svm_out(X_val),
        'test': rbf_svm_out(X_te),
    }

    # Decision Tree
    decision_tree = decision_tree_fit(X_tr, y_tr)
    def decision_tree_out(X):
        return from_scores(decision_tree.predict_proba(X))
    out['Decision Tree'] = {
        'val': decision_tree_out(X_val),
        'test': decision_tree_out(X_te),
    }

    # Random Forest
    random_forest = random_forest_fit(X_tr, y_tr)
    def random_forest_out(X):
        return from_scores(random_forest.predict_proba(X))
    out['Random Forest'] = {
        'val': random_forest_out(X_val),
        'test': random_forest_out(X_te),
    }

    # AdaBoost
    adaboost = adaboost_fit(X_tr, y_tr)
    def adaboost_out(X):
        return from_scores(adaboost.predict_proba(X))
    out['AdaBoost'] = {
        'val': adaboost_out(X_val),
        'test': adaboost_out(X_te),
    }

    return out


if __name__ == "__main__":
    N_RUNS = 30
    output_dir = Path(__file__).resolve().parent / 'results'
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [] # one row per (run, feature_set, classifier, split)

    for seed in range(N_RUNS):
        for set_name, (X_tr, y_tr, X_val, y_val, X_te, y_te, test_index, sel_feats) in run_pipeline(seed).items():
            results_by_clf = fit_and_score(X_tr, y_tr, X_val, y_val, X_te)
            for clf_name, parts in results_by_clf.items():
                for split_name, y_true in [('val', y_val), ('test', y_te)]:
                    y_pred, scores = parts[split_name]
                    m = evaluate(y_true, y_pred, scores, class_labels)
                    records.append({
                        'run': seed,
                        'set': set_name,
                        'clf': clf_name,
                        'split': split_name,
                        'best_k': parts.get('k', np.nan),
                        **m,
                    })

    results = pd.DataFrame(records)
    #results.to_csv(output_dir / 'results_per_run.csv', index=False)
    results.to_csv(output_dir / 'top_8_results_per_run.csv', index=False)
    metric_cols = ['Sensitivity', 'Specificity', 'Precision', 'F1', 'ROC-AUC']

    def iqr(s):
        return s.quantile(0.75) - s.quantile(0.25)

    #print(run_pipeline(0, 8)['Original'][-1])

    summary = results.groupby(['set', 'clf', 'split'])[metric_cols].agg(['mean', 'std', 'median', iqr])
    p = results[results.split == 'val'].pivot_table(index='run', columns=['set', 'clf'], values='F1')
    #print(wilcoxon(p[('LDA', 'Bayes')], p[('LDA', 'Linear SVM')]))

    test = results[results.split == 'test']
    g = test.groupby(['set', 'clf'])[metric_cols]
    table = g.mean().round(3).astype(str) + ' ± ' + g.std().round(3).astype(str)
    print(table.to_string())
    #summary.to_csv(output_dir / 'summary.csv')
    summary.to_csv(output_dir / 'top_8_summary.csv')

    mean = g.mean()['F1'].unstack('set')
    std = g.std()['F1'].unstack('set')
    mean.plot.bar(yerr=std, capsize=3, figsize=(10, 5))
    plt.ylabel('Macro F1 (test)'); plt.tight_layout(); plt.show()