# Earlier ensemble pilot

This folder preserves the earlier experiment cited in Table 8 of the report. It is separate from the current 30-seed study in Main.py and Experiments.py.

## Files

- `Ensemble_Pilot.py`: the complete earlier script recovered from the pre-alignment backup. Only two introductory comment lines have been added; its algorithms are unchanged. Its existing generative-AI disclosure has been retained.
- `results/validation_runs.csv`: the original 360 validation records.
- `results/validation_summary.csv`: the original means and sample standard deviations, checked against those records.

## Protocol

A fixed 15% test split uses seed 42. The remaining development data are split into training and validation five times, with seeds 42 to 46. The script compares all encoded features and the top five Kruskal-Wallis features, each with Original, PCA and LDA representations. Nine classifier variants and three majority-vote combinations produce 360 validation records. Voting ties follow the sorted class-label order.

Table 8 uses only the all-feature LDA rows: Linear SVM as a reference and the three voting combinations. These results must not be pooled with the later top-eight, 30-seed study. The script also includes the earlier final test assessment and plots; these are not the current final model assessment.

## Run

From the repository root, with the project Python environment:

```powershell
python ensemble/Ensemble_Pilot.py
```

The script reads `diabetes_risk.csv` from the current working directory. It prints metrics and displays plots. The CSVs here are preserved outputs of the earlier execution; the original script does not write these CSVs automatically. No new experiments were run during recovery.
