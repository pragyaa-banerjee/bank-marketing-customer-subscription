<img width="816" height="633" alt="image" src="https://github.com/user-attachments/assets/83fbafd7-d24e-49de-9a2b-925d8b3e134f" />

# To Subscribe Or Not to Subscribe: Predicting Customer Responses to Bank Marketing Campaigns

Pragyaa Banerjee and Haruka Zambeck | DATA 3461 Machine Learning | University of Texas at Arlington

## Overview
We predict term deposit subscriptions using customer characteristics and marketing interactions. We compare a majority-class baseline, Logistic Regression, weighted Logistic Regression, Random Forest and weighted XGBoost. We also explore permutation importance and K-means customer segmentation.

## Dataset
[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), DOI: 10.24432/C5K306. We use `bank.csv` (4,521 rows, 16 original predictors and one target). The notebook automatically downloads the [archive](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip), opens `bank.zip` and reads `bank.csv` with a semicolon separator. Internet access is required. For manual retrieval, download the archive and extract the nested `bank.zip` and `bank.csv`; replace the download cell with `df = pd.read_csv('bank.csv', sep=';')` if the CSV is in the notebook directory.

## Setup and execution
Use Python 3.11 or 3.12 as a suggested environment. From the repository directory, run:

```bash
python -m venv .venv
```

Activate the environment (`.venv\\Scripts\\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook ML_finalproject_Final_code.ipynb
```

Select the Python environment you installed the packages into, restart the kernel and run all cells in order. Alternatively, open the notebook in Google Colab and install any missing dependencies. The notebook includes saved outputs for reference. Package versions may affect exact numerical results; the original environment versions were not recorded in the notebook metadata.

## Methodology
- Fixed age and balance groups, feature selection and categorical encoding.
- Stratified 80/20 train-test split (seed 42); preprocessing fitted on training data and within cross-validation folds.
- Stratified five-fold cross-validation using average precision for model comparisons.
- Class weighting motivated by low recall in the original Logistic Regression model.
- Permutation importance using ROC-AUC and exploratory K-means on standardized training features.

## Main results
| Model | Test accuracy | Test recall | Test F1 | Mean CV AP |
|---|---:|---:|---:|---:|
| Majority baseline | 0.8851 | 0 | 0 | — |
| Logistic Regression | 0.8862 | 0.0288 | 0.0550 | 0.2449 |
| Weighted Logistic Regression | 0.6387 | 0.6731 | 0.2998 | 0.2391 |
| Random Forest | 0.8685 | 0.1250 | 0.1793 | 0.2037 |
| Weighted XGBoost | 0.7525 | 0.2885 | 0.2113 | 0.2047 |

Class weighting increased correctly identified subscribers from 3 to 70 out of 104, with more false positives. Ranking performance remained similar between Logistic Regression configurations. K-means achieved a silhouette score of approximately 0.1966 for 10 clusters, indicating weak separation.

## Limitations
Earlier test-set reuse limits evaluation independence. Results may not generalize beyond this banking context. Retained campaign variables must be available at prediction time. Feature importance and clustering are exploratory and do not establish causation. Marketing costs and returns are unavailable.
