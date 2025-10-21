# Malware Detection Capstone Project

This repository contains the final deliverables for the **AICS Capstone Project: Complete Malware Detection System**. It implements the full machine‑learning lifecycle for detecting malicious Windows PE executables using a combination of engineered features, supervised classifiers and an interactive Streamlit application.

## Project Structure

```
capstone_project/
├── app_components/            # Reusable Python modules for data loading, prediction and visualisation
│   ├── data_loader.py         # Functions to load and preprocess datasets
│   ├── model_predictor.py     # Wrapper class around the trained model pipeline
│   ├── visualizations.py      # Helper functions for plotting
│   └── utils.py               # Miscellaneous helpers
├── models/                    # Saved artefacts created by the training notebook
│   ├── best_model.pkl         # Fitted pipeline containing classifier and scaler
│   ├── preprocessing_pipeline.pkl # Standalone scaler for consistent preprocessing
│   └── model_metadata.json    # Metrics and feature ordering information
├── capstone_malware_detection.ipynb # End‑to‑end notebook implementing the ML lifecycle
├── streamlit_app.py           # Streamlit web application exposing the model
├── requirements.txt           # Python dependencies
└── README.md                  # This documentation
```

## Prerequisites

Ensure you have Python 3.9+ installed. All required packages are listed in `requirements.txt`. Optionally, you may install and run the application via Docker (see below).

## Setup and Usage

### Local environment

1. **Install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run the Streamlit app**

   From within the `capstone_project` directory, execute:

   ```bash
   streamlit run streamlit_app.py
   ```

   The app will start on `localhost:8501`. Use the sidebar navigation to access the different pages.

3. **Upload data**

   The application expects CSV files with the same feature columns as the training dataset (e.g., PE header fields). For single file analysis, upload one or more rows; for batch analysis, upload a multi‑row CSV. Predictions and probabilities will be returned for each sample.

### Docker deployment

To build and run the application in a container:

```bash
# Build the Docker image
docker build -t malware_app .

# Run the container exposing Streamlit on port 8501
docker run -p 8501:8501 malware_app
```

Navigate to `http://localhost:8501` in your browser to use the dashboard.

## Capstone Notebook

The Jupyter notebook `capstone_malware_detection.ipynb` documents the entire machine‑learning lifecycle:

- **Phase 1:** Data collection and exploration
- **Phase 2:** Preprocessing pipeline and feature engineering
- **Phase 3:** Exploratory data analysis and visualisations
- **Phase 4:** Feature selection and importance analysis
- **Phase 5:** Model training and evaluation
- **Phase 6:** Detailed model comparison and confusion matrix analysis
- **Phase 7:** Model deployment, saving artefacts and sample predictions
- **Phase 8:** Documentation and professional reporting

Running the notebook from top to bottom will reproduce the experiments and regenerate the saved artefacts in the `models/` directory.

### Key Enhancements Beyond the Basics

The latest version of this project integrates several advanced capabilities beyond a standard ML workflow:

- **Unsupervised anomaly features:** Isolation Forest, K‑Means and One‑Class SVM scores (plus a consensus flag) are computed and merged into the dataset to capture anomalous patterns beyond labelled malware.
- **Ensemble methods:** In addition to individual classifiers, soft voting and stacking ensembles are trained and evaluated, capturing complementary strengths of different algorithms.
- **Hybrid detection:** A simple OR rule combines the best supervised model with the unsupervised consensus to flag potential malware missed by pure classifiers.
- **Statistical significance & latency:** The paired McNemar test compares the top two models, and median/p95 prediction latency is reported to gauge operational performance.
- **Adversarial probe:** High‑importance features are perturbed slightly to simulate evasion attempts, and the drop in recall is measured to assess robustness.
- **Interactive EDA:** The Streamlit data explorer now includes interactive Plotly scatter plots with filtering sliders, PCA anomaly clusters, and correlation heatmaps.
- **Confidence‑based decisions:** On single‑file analysis, you can configure low/high probability thresholds to auto‑classify samples or flag them for analyst review.

## Future Work

- **Explainable AI:** Integrate SHAP or LIME to provide per‑sample explanations of why a prediction was made.
- **Real PE extraction:** Extend the data loader to parse raw PE files and compute features on the fly, enabling true end‑to‑end prediction from executable input.
- **Adversarial robustness:** Evaluate the model against evasive malware and adversarial perturbations, implementing defences where necessary.

## License

This project is provided for educational purposes within the context of the AICS course.