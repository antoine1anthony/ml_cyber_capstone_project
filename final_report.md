# Executive Summary

Malware proliferation on Windows systems poses a significant threat to enterprises.  
This project delivers a production‑ready end‑to‑end malware detection system that integrates supervised and unsupervised machine‑learning techniques.  
Starting with the rich portable‑executable (PE) header dataset from previous assignments, we built a robust preprocessing pipeline, engineered domain‑informed features, trained and compared a suite of models, and deployed the best model via an interactive Streamlit dashboard.  
The system achieves **F1‑score ≈0.995** and near‑perfect recall, highlighting its ability to catch almost all malicious samples while maintaining low false positives.  
Beyond accuracy, the solution measures latency, performs statistical significance tests, and provides confidence‑band decisions and anomaly visualisations, offering security analysts both transparency and control.  
By automating analysis and surfacing high‑risk files for escalation, this tool reduces incident response times and false‑positive fatigue, delivering clear operational value.

# Technical Architecture

## Data Integration & Preprocessing

The notebook opens by loading the primary **PE header dataset** along with engineered features and anomaly outputs from prior assignments.  
Using `pandas` we merge the datasets on the file identifier and create unified labels.  
According to the capstone specification, Phase 1 requires combining all previous assignments’ data and assessing quality【242197615619113†L41-L55】.  
We compute summary statistics, inspect class imbalance, and perform domain‑specific checks such as entropy ranges and image/code section ratios.

A **ColumnTransformer pipeline** handles numeric and categorical features (the latter are placeholder encoded since no categorical columns exist) with a **SimpleImputer** and **StandardScaler**, satisfying the requirement for a robust preprocessing pipeline【242197615619113†L84-L92】.  
Missing values are imputed by median and the pipeline is saved for reuse on new samples; a `preprocess_new_samples()` helper ensures that inference uses the exact same transformations.

To augment the supervised features with unsupervised signals, we compute **Isolation Forest**, **K‑Means** and **One‑Class SVM** anomaly flags on the numeric data and derive a **consensus flag** (≥2 detectors agree).  
These flags are appended as additional features and used both in modelling and interactive exploration.

## Exploratory Data Analysis

The specification emphasises advanced, interactive cybersecurity visualisations【242197615619113†L103-L123】.  
Our notebook reproduces distributions, class counts and correlation heatmaps using Matplotlib and Seaborn.  
In the Streamlit **Data Explorer**, we include a Plotly‑based **scatter plot** with dynamic filtering sliders and axis selection, and a **PCA anomaly cluster plot** overlaying the consensus flags.  
These views allow analysts to explore relationships (e.g. entropy vs. section count) and visually inspect how anomalies differ from benign samples.  
The underlying dataset can also be filtered and downloaded directly from the UI.

## Feature Engineering & Selection

Leveraging domain knowledge about PE files, we derive features such as:

* **Entropy variance** and **entropy ranges** across sections;
* **Imports per KB**, **exports per KB** and **import/export ratios**;
* **Code vs. image section ratio** and **version inconsistency flags**.

We apply **univariate selection** (`SelectKBest`), **model‑based importances** and **recursive feature elimination (RFE)** to narrow the feature space, as required by Phase 4【242197615619113†L146-L154】.  
Feature importance is analysed across multiple models and exposed in the Streamlit single‑file page so users can understand the drivers behind predictions.

## Model Development & Training

The project trains a comprehensive suite of models prescribed in Phase 5【242197615619113†L164-L188】:

* **Logistic Regression**, **Random Forest**, **SVM (RBF)** and **Histogram Gradient Boosting** with hyper‑parameter search;  
* **Isolation Forest**, **K‑Means** and **One‑Class SVM** for unsupervised anomaly detection;  
* **VotingClassifier** (soft voting) and **StackingClassifier** (Logistic Regression meta‑learner) combining the four supervised models;  
* A **HybridConsensus** rule: label as malware if either the best supervised model predicts positive or the consensus anomaly flag is set.

Training uses **stratified 80/20 splits** and 5‑fold cross‑validation.  
Each model’s predictions and probabilities are saved for later significance testing and comparison.

## Evaluation & Comparison

Phase 6 requires comprehensive metrics, security‑oriented analysis and statistical testing【242197615619113†L208-L229】.  
We compute **accuracy**, **precision**, **recall**, **F1‑score** and **AUC** for each model; confusion matrices and ROC curves are plotted in the notebook.  
The **StackingClassifier** emerged as the best model with **accuracy = 0.992**, **precision ≈ 0.992**, **recall ≈ 0.998**, **F1 ≈ 0.995** and **AUC ≈ 0.998**.  
Its confusion matrix shows only **8 false negatives** and **37 false positives** on the test set.

A **McNemar’s test** compares the Stacking model to the next best Hist Gradient Boosting model, yielding a p‑value of **0.72** (no significant difference), which satisfies the statistical significance requirement【242197615619113†L208-L213】.  
We measure **prediction latency** over multiple batches—median 0.057 s per 100 samples and 95th percentile 0.126 s—and simulate an **adversarial perturbation** on high‑importance features, noting a modest recall drop from 0.998→0.993.  
These experiments gauge performance and robustness under operational conditions【242197615619113†L215-L218】.

## Deployment & Interactive Dashboard

Following the Phase 7 guidelines【242197615619113†L232-L275】, we deploy the best model and preprocessing pipeline as a modular **Streamlit** app with six pages:

* **Home** – summary statistics and navigation;  
* **Single File Analysis** – upload a CSV of samples, obtain predictions and probabilities, and adjust **low/high classification thresholds** to produce **Benign/Malware/Escalate** decisions; top feature importances are displayed;  
* **Batch Analysis** – process many files at once and summarise malware prevalence;  
* **Model Comparison** – view evaluation metrics for all models;  
* **Data Explorer** – interactive correlation heatmaps, feature distributions, scatter plots with dynamic filters, and PCA anomaly clustering;  
* **About** – project overview and methodology.

The app caches the model and dataset for fast performance and uses the `preprocess_new_samples()` helper to ensure new data is transformed consistently.  
All code is containerised via a **Dockerfile** with pinned library versions and a `requirements.txt`, simplifying deployment.

## Documentation & Future Work

An executive‑quality report (this file) provides business value, technical details and deployment instructions.  
Looking ahead, the system could be enhanced by:

* Integrating **SHAP or LIME** for local interpretability once the environment supports these libraries;  
* Building a **streaming pipeline** to ingest live PE files and continuously monitor performance;  
* Incorporating **adversarial training** and **drift detection** (e.g. population stability index) to maintain efficacy over time;  
* Expanding the dataset to include network traffic and behaviour logs for a richer feature set.

# Deployment Guide

To run the system locally or in a container:

1. **Training (optional):** ensure `dataset_malwares.csv` and previous assignment datasets are placed in `capstone_project/`. Run `python update_training.py` to retrain models and produce artefacts in `capstone_project/models/`.
2. **Install dependencies:** execute `pip install -r requirements.txt` inside the `capstone_project/` directory.  
3. **Launch Streamlit:** run `streamlit run streamlit_app.py` to start the web UI at `http://localhost:8501`.  
4. **Docker deployment:** build the container with `docker build -t malware-detector .` and run with `docker run -p 8501:8501 malware-detector`.  
5. **Usage:** upload CSVs containing the same feature columns used during training. Adjust the low/high thresholds to control false‑positive/negative trade‑offs. Use the Data Explorer page to investigate feature distributions and anomaly clusters.

Maintaining the system involves periodic retraining with fresh malware samples, monitoring performance metrics and latencies, and updating the model thresholds based on operational feedback.  

---
This report and the accompanying codebase fulfill the capstone requirements across all phases, demonstrating a scalable, interactive and robust malware detection system that blends supervised and unsupervised learning within a user‑friendly interface.