# Credit Risk Classification — ML Assignment 2
 
**GitHub repo:** https://github.com/2025ac05276-AIML/ml-assignment  
**Live app:** `<paste your Streamlit Community Cloud link here once deployed>`
 
---
 
## a. Problem statement
 
Banks need to decide whether a loan applicant is likely to default before the loan
is granted. This project treats that decision as a **binary classification**
problem: given an applicant's financial and personal attributes, predict whether
they represent a *good* or a *bad* credit risk.
 
The business asymmetry matters here. Approving a bad applicant (a false negative on
the "bad" class) costs the bank the outstanding principal, while rejecting a good
applicant only costs the foregone interest. Recall on the bad-credit class is
therefore more important than raw accuracy, and because the classes are imbalanced
(70/30), **MCC and AUC are used as the headline metrics** rather than accuracy.
 
## b. Dataset description
 
| Property | Value |
|---|---|
| Name | Statlog (German Credit Data) |
| Source | UCI Machine Learning Repository |
| Instances | 1,000 |
| Features | 20 (13 categorical, 7 numeric) |
| Target | `credit_risk` — 0 = good credit, 1 = bad credit |
| Class balance | 700 good / 300 bad (70% / 30%) |
| Missing values | None |
| Train / test split | 800 / 200, stratified, `random_state=42` |
 
Representative features: status of existing checking account, duration in months,
credit history, purpose of the loan, credit amount, savings account balance, years
in present employment, installment rate as a percentage of disposable income, age,
housing status, number of existing credits, and job category.
 
The original file encodes the target as 1 = good and 2 = bad. This is remapped to
0/1 with **1 marking the bad-credit class**, so that precision and recall read in
the intuitive direction (recall = the share of genuinely risky applicants the model
catches).
 
### Preprocessing
 
- The 13 categorical columns are one-hot encoded (`handle_unknown="ignore"`, so the
  app does not break on an unseen category in an uploaded CSV).
- The 7 numeric columns are standardised. This matters for kNN and Logistic
  Regression, which are distance- and scale-sensitive; the tree models are
  unaffected either way.
- Both steps live inside a scikit-learn `Pipeline`, so the identical transformation
  is applied at training time and at prediction time in the app. Fitting the
  encoder/scaler only on the training split avoids leaking test information.
## c. GitHub repository link
 
https://github.com/2025ac05276-AIML/ml-assignment
 
```
project-folder/
├── app.py                  # Streamlit front-end
├── train_models.py         # trains all models, writes artefacts
├── requirements.txt
├── README.md
├── test_data.csv           # 200-row held-out test split
├── data/
│   └── german.csv          # raw dataset
└── model/
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    ├── random_forest_ensemble.joblib
    ├── gradient_boosting_ensemble.joblib
    ├── metrics.json
    ├── meta.json
    └── comparison_table.csv
```
 
## d. Models used
 
All models are trained on the same 800-row training split and evaluated on the same
200-row held-out test split.
 
### Comparison table
 
| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7800 | 0.8040 | 0.6667 | 0.5333 | 0.5926 | 0.4496 |
| Decision Tree | 0.6500 | 0.6760 | 0.4342 | 0.5500 | 0.4853 | 0.2293 |
| kNN | 0.7550 | 0.7469 | 0.6667 | 0.3667 | 0.4731 | 0.3557 |
| Naive Bayes | 0.6950 | 0.7411 | 0.4937 | 0.6500 | 0.5612 | 0.3415 |
| Random Forest (Ensemble) | 0.7650 | 0.7993 | 0.6970 | 0.3833 | 0.4946 | 0.3851 |
| Gradient Boosting (Ensemble) | 0.7950 | 0.7927 | 0.6939 | 0.5667 | 0.6239 | 0.4896 |
 
> Note: predicting "good" for every applicant would already score 0.70 accuracy on
> this dataset. Accuracy alone is therefore misleading, which is why MCC is used to
> rank the models — it is the only metric here that accounts for all four cells of
> the confusion matrix and stays honest under class imbalance.
 
### Observations
 
| ML Model Name | Observation about model performance |
|---|---|
| **Logistic Regression** | Strongest AUC of all six (0.8040), meaning its ranking of applicants by risk is the most reliable. Credit risk turns out to be close to linearly separable in this feature space once the categorical variables are one-hot encoded, so the simplest model competes with the ensembles. Balanced precision (0.6667) and recall (0.5333), and it is also the most interpretable — coefficients map directly onto risk factors, which matters for lending decisions that have to be explained to a regulator. |
| **Decision Tree** | Clearly the weakest (MCC 0.2293, AUC 0.6760). A single tree makes hard axis-aligned splits and cannot express the gradual accumulation of risk that this data shows. Even constrained to `max_depth=6` with `min_samples_leaf=10` it overfits the training split and generalises poorly. Its precision of 0.4342 means most of its bad-credit flags are false alarms. |
| **kNN** | Middling accuracy (0.7550) hiding the worst recall of the six (0.3667) — it misses nearly two-thirds of genuinely bad applicants. With 20 features one-hot expanded to a much wider space, distances become less discriminative (curse of dimensionality), and the majority class dominates most neighbourhoods, so borderline cases get pulled towards "good". |
| **Naive Bayes** | The mirror image of kNN: the best recall of all six (0.6500) but the second-worst precision (0.4937). Its feature-independence assumption is plainly violated here (credit amount and duration are strongly related, as are employment and savings), which pushes its probability estimates towards the extremes. It over-flags, so it would be usable only as a cheap first-pass screen ahead of a stricter model. |
| **Random Forest (Ensemble)** | Best precision of the six (0.6970) and a strong AUC (0.7993) — when it flags an applicant as risky it is usually right. But recall is low (0.3833), because averaging hundreds of trees over an imbalanced set biases the majority vote towards the 70% "good" class. Bagging fixes the single tree's variance problem (MCC 0.2293 → 0.3851) without fixing its class-imbalance problem. |
| **Gradient Boosting (Ensemble)** | **Overall winner.** Best accuracy (0.7950), best F1 (0.6239) and best MCC (0.4896). Boosting fits each successive tree to the errors of the previous ones, so the minority bad-credit cases keep getting re-weighted instead of being averaged away — which is exactly why it beats Random Forest on recall (0.5667 vs 0.3833) while holding almost identical precision. |
| **Overall winner for this dataset** | **Gradient Boosting**, on MCC (0.4896) and F1 (0.6239). Worth noting that Logistic Regression is a close second on MCC (0.4496) and actually wins on AUC (0.8040 vs 0.7927) — so if the model has to be explained to an auditor, or if the output is a risk *ranking* rather than a hard accept/reject decision, Logistic Regression is the more sensible production choice despite scoring lower overall. |
 
## e. Streamlit app features
 
| Requirement | Where it is implemented |
|---|---|
| Dataset upload (CSV) | Sidebar `st.file_uploader`, accepts the 200-row `test_data.csv` |
| Model selection dropdown | Sidebar `st.selectbox` listing all six trained models |
| Display of evaluation metrics | Six `st.metric` cards — Accuracy, AUC, Precision, Recall, F1, MCC |
| Confusion matrix / classification report | Seaborn heatmap plus a full per-class `classification_report` table |
 
Additional features: a "compare all models at once" toggle that scores all six on
the uploaded file and highlights the best value per column, an ROC curve for the
selected model, and a download button for the predictions.
 
## f. How to run locally
 
```bash
pip install -r requirements.txt
python train_models.py      # writes model/ and test_data.csv
streamlit run app.py
```
 
Then upload `test_data.csv` through the sidebar.