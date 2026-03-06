"""
Fairness Analysis of ML Models Using IBM AIF360
*********************************************** 
Title - Adult Income Dataset
Protected attribute: Sex (Male=privileged, Female=unprivileged)

Reproducibility:
    pip install -r requirements.txt
    python fairness_analysis.py

Outputs: eda_plot.png, fairness_comparison.png, results_summary.txt
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from aif360.datasets import AdultDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing

# Configurations 
RANDOM_SEED = 42
TRAIN_RATIO = 0.7
PRIVILEGED_GROUPS = [{'sex': 1}]   # Male
UNPRIVILEGED_GROUPS = [{'sex': 0}]  # Female


def load_and_preprocess_data():
    """Load Adult dataset, handle missing values, encode categoricals."""
    # fnlwgt is sample weight - not useful as a feature, can introduce bias
    dataset = AdultDataset(
        protected_attribute_names=['sex'],
        privileged_classes=[['Male']],
        features_to_drop=['fnlwgt']
    )
    return dataset


def run_eda(dataset):
    """Exploratory analysis: stats, visualizations."""
    df, _ = dataset.convert_to_dataframe()

    print("\n--- Statistical Summary (numeric features) ---")
    numeric_cols = ['age', 'education-num', 'hours-per-week']
    print(df[numeric_cols].describe())

    # Income distribution by sex
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.countplot(x='sex', hue='income', data=df, palette='Set2', ax=axes[0])
    axes[0].set_title("Income Distribution by Sex")
    axes[0].set_xlabel("Sex (0=Female, 1=Male)")
    axes[0].set_ylabel("Count")
    axes[0].legend(title="Income >50K", labels=["<=50K", ">50K"])

    # Hours per week by sex - shows potential confounding
    sns.boxplot(x='sex', y='hours-per-week', data=df, ax=axes[1], palette='pastel')
    axes[1].set_title("Hours per Week by Sex")
    axes[1].set_xlabel("Sex (0=Female, 1=Male)")

    plt.tight_layout()
    plt.savefig("eda_plot.png", bbox_inches='tight')
    plt.close()
    print("Saved eda_plot.png")

    return df


def print_performance_metrics(y_true, y_pred, label=""):
    """Print standard classification metrics."""
    print(f"\n--- {label} ---")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"ROC-AUC:   {roc_auc_score(y_true, y_pred):.3f}")


def get_fairness_metrics(metric_obj):
    """Extract fairness metrics from ClassificationMetric object."""
    return {
        'spd': metric_obj.statistical_parity_difference(),
        'di': metric_obj.disparate_impact(),
        'eod': metric_obj.equal_opportunity_difference(),
        'aod': metric_obj.average_odds_difference(),
    }


def print_fairness_metrics(metric_obj, label=""):
    """Print group-wise accuracy and fairness metrics."""
    print(f"\n--- {label} ---")
    print(f"Accuracy (Privileged/Male):     {metric_obj.accuracy(privileged=True):.3f}")
    print(f"Accuracy (Unprivileged/Female): {metric_obj.accuracy(privileged=False):.3f}")
    fm = get_fairness_metrics(metric_obj)
    print(f"Statistical Parity Diff (SPD):  {fm['spd']:.3f}")
    print(f"Disparate Impact (DI):          {fm['di']:.3f}")
    print(f"Equal Opportunity Diff (EOD):  {fm['eod']:.3f}")
    print(f"Average Odds Diff (AOD):        {fm['aod']:.3f}")
    return fm


def plot_fairness_comparison(baseline_metrics, mitigated_metrics):
    """Bar chart comparing baseline vs mitigated fairness."""
    labels = ['SPD', 'DI', 'EOD', 'AOD']
    baseline_vals = [baseline_metrics['spd'], baseline_metrics['di'],
                     baseline_metrics['eod'], baseline_metrics['aod']]
    mitigated_vals = [mitigated_metrics['spd'], mitigated_metrics['di'],
                      mitigated_metrics['eod'], mitigated_metrics['aod']]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, baseline_vals, width, label='Baseline', color='tomato')
    ax.bar(x + width/2, mitigated_vals, width, label='Mitigated (Reweighed)', color='mediumseagreen')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axhline(1, color='gray', linestyle='--', linewidth=0.8, label='Ideal DI (1.0)')
    ax.set_ylabel('Metric Value')
    ax.set_title('Fairness Metrics: Baseline vs Mitigated')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='lower right')
    plt.savefig("fairness_comparison.png", bbox_inches='tight')
    plt.close()
    print("Saved fairness_comparison.png")


def save_results_summary(baseline_perf, mitigated_perf, baseline_fm, mitigated_fm):
    """Write summary table to file for report."""
    with open("results_summary.txt", "w") as f:
        f.write("Model Performance and Fairness Metrics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"{'Metric':<25} {'Baseline':>12} {'Mitigated':>12}\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Accuracy':<25} {baseline_perf['acc']:>12.3f} {mitigated_perf['acc']:>12.3f}\n")
        f.write(f"{'Precision':<25} {baseline_perf['prec']:>12.3f} {mitigated_perf['prec']:>12.3f}\n")
        f.write(f"{'Recall':<25} {baseline_perf['rec']:>12.3f} {mitigated_perf['rec']:>12.3f}\n")
        f.write(f"{'F1-Score':<25} {baseline_perf['f1']:>12.3f} {mitigated_perf['f1']:>12.3f}\n")
        f.write(f"{'ROC-AUC':<25} {baseline_perf['auc']:>12.3f} {mitigated_perf['auc']:>12.3f}\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'SPD':<25} {baseline_fm['spd']:>12.3f} {mitigated_fm['spd']:>12.3f}\n")
        f.write(f"{'Disparate Impact':<25} {baseline_fm['di']:>12.3f} {mitigated_fm['di']:>12.3f}\n")
        f.write(f"{'EOD':<25} {baseline_fm['eod']:>12.3f} {mitigated_fm['eod']:>12.3f}\n")
        f.write(f"{'AOD':<25} {baseline_fm['aod']:>12.3f} {mitigated_fm['aod']:>12.3f}\n")
    print("Saved results_summary.txt")


def main():
    print("=" * 50)
    print("Fairness Analysis - Adult Income Dataset")
    print("=" * 50)

    # --- Task 1: Load, EDA, Preprocess ---
    print("\n[Task 1] Loading dataset...")
    dataset_orig = load_and_preprocess_data()
    run_eda(dataset_orig)

    # Split 70-30
    dataset_train, dataset_test = dataset_orig.split([TRAIN_RATIO], shuffle=True, seed=RANDOM_SEED)

    # Scale features - helps with tree-based models too when features have different scales
    scaler = StandardScaler()
    dataset_train.features = scaler.fit_transform(dataset_train.features)
    dataset_test.features = scaler.transform(dataset_test.features)

    # --- Task 2: Train baseline model ---
    print("\n[Task 2] Training baseline Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_SEED)
    rf.fit(dataset_train.features, dataset_train.labels.ravel())

    y_pred = rf.predict(dataset_test.features)
    dataset_test_pred = dataset_test.copy(deepcopy=True)
    dataset_test_pred.labels = y_pred

    baseline_perf = {
        'acc': accuracy_score(dataset_test.labels, y_pred),
        'prec': precision_score(dataset_test.labels, y_pred, zero_division=0),
        'rec': recall_score(dataset_test.labels, y_pred, zero_division=0),
        'f1': f1_score(dataset_test.labels, y_pred, zero_division=0),
        'auc': roc_auc_score(dataset_test.labels, y_pred),
    }
    print_performance_metrics(dataset_test.labels, y_pred, "Baseline Model Performance")

    # --- Task 3: Fairness assessment ---
    print("\n[Task 3] Computing fairness metrics (baseline)...")
    metric_baseline = ClassificationMetric(
        dataset_test, dataset_test_pred,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS
    )
    baseline_fm = print_fairness_metrics(metric_baseline, "Baseline Group-wise & Fairness")

    # --- Task 4: Mitigation ---
    print("\n[Task 4] Applying Reweighing mitigation...")
    rw = Reweighing(
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS
    )
    dataset_transf = rw.fit_transform(dataset_train)

    rf_mitigated = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_SEED)
    rf_mitigated.fit(
        dataset_transf.features,
        dataset_transf.labels.ravel(),
        sample_weight=dataset_transf.instance_weights
    )

    y_pred_mit = rf_mitigated.predict(dataset_test.features)
    dataset_test_mit_pred = dataset_test.copy(deepcopy=True)
    dataset_test_mit_pred.labels = y_pred_mit

    mitigated_perf = {
        'acc': accuracy_score(dataset_test.labels, y_pred_mit),
        'prec': precision_score(dataset_test.labels, y_pred_mit, zero_division=0),
        'rec': recall_score(dataset_test.labels, y_pred_mit, zero_division=0),
        'f1': f1_score(dataset_test.labels, y_pred_mit, zero_division=0),
        'auc': roc_auc_score(dataset_test.labels, y_pred_mit),
    }
    print_performance_metrics(dataset_test.labels, y_pred_mit, "Mitigated Model Performance")

    metric_mitigated = ClassificationMetric(
        dataset_test, dataset_test_mit_pred,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS
    )
    mitigated_fm = print_fairness_metrics(metric_mitigated, "Mitigated Group-wise & Fairness")

    # Visualizations and output
    plot_fairness_comparison(baseline_fm, mitigated_fm)
    save_results_summary(baseline_perf, mitigated_perf, baseline_fm, mitigated_fm)

    print("\nDone. Outputs: eda_plot.png, fairness_comparison.png, results_summary.txt")


if __name__ == "__main__":
    main()
