# INTELLIGENT PREDICTIVE MAINTENANCE SYSTEM

**AI-Powered Industrial Equipment Monitoring and Failure Prediction**

---

## 1. Project Introduction

The **Intelligent Predictive Maintenance System** is a production-structured industrial AI web platform built with **Python, Streamlit, Scikit-learn, XGBoost, Isolation Forest, SHAP, Plotly, and SQLite**. It enables manufacturing reliability teams to monitor machine telemetry, detect abnormal sensor patterns, predict equipment failure probabilities, explain model risk factors, manage industrial assets, and track maintenance alerts and historical interventions.

---

## 2. Problem Statement

Industrial equipment continuously generates operating telemetry such as temperature, rotational speed (RPM), torque, and tool wear. Unexpected equipment failures cause:

- Unplanned production downtime
- Significant financial and scrap losses
- Secondary equipment damage
- Escalating emergency maintenance costs
- Reduced Overall Equipment Effectiveness (OEE)

Fixed-interval preventive schedules either replace components too early or fail to catch rapid degradation between inspections.

---

## 3. Proposed Solution

This system replaces reactive and static maintenance workflows with a modular predictive maintenance platform that:

1. Ingests and cleans official **UCI AI4I 2020 Predictive Maintenance** data without target leakage.
2. Trains, compares, calibrates, and versions supervised failure classifiers alongside an unsupervised **Isolation Forest** anomaly detector.
3. Provides an interactive **Streamlit** monitoring platform with persistent **SQLite** storage, configurable risk thresholds, SHAP-based feature explanations, rule-based inspection suggestions, and reproducible live sensor simulation.

---

## 4. Architecture Diagram

```mermaid
flowchart LR
    A["UCI AI4I 2020 CSV / Manual Upload"] --> B["Data Loader & Validator"]
    B --> C["Data Cleaning & Leakage Guard"]
    C --> D["Feature Engineering"]
    D --> E["Model Training (LR / RF / XGBoost + Calibration)"]
    D --> F["Isolation Forest Anomaly Detector"]
    E --> G["Joblib Model Bundle (active_model.joblib)"]
    F --> G
    H["Live Sensor Simulator / Manual Entry"] --> I["Prediction Engine + SHAP Explainability"]
    G --> I
    I --> J["Rule-Based Recommendation & Alert Engine"]
    I --> K["SQLite Database (8 Relational Tables)"]
    J --> K
    K --> L["Streamlit Multi-Page Dashboard (10 Pages)"]
```

---

## 5. Technology Stack

- **Frontend:** Streamlit, Plotly, Custom Industrial Navy & White CSS
- **Backend:** Python 3.11+, Pandas, NumPy
- **Machine Learning & Explainability:** Scikit-learn, XGBoost, Isolation Forest, CalibratedClassifierCV, SHAP, Joblib
- **Offline Visualization & Analysis:** Matplotlib, Seaborn, Jupyter Notebook
- **Database:** SQLite3 with foreign keys, indexes, and transactional commits
- **Testing:** Pytest

---

## 6. Dataset Source & Description

- **Official Dataset:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (~10,000 synthetic industrial milling records reflecting real predictive maintenance phenomena).
- **Legitimate Input Features:**
  - `Type` (`L`, `M`, `H` product quality variant)
  - `Air temperature [K]`
  - `Process temperature [K]`
  - `Rotational speed [rpm]`
  - `Torque [Nm]`
  - `Tool wear [min]`
- **Target Variable:** `Machine failure` (`0` = No failure, `1` = Failure; ~3.4% positive class).

> **Important Sensor Disclosure:** The official UCI AI4I 2020 dataset does **not** include vibration, pressure, or voltage readings. Vibration (`mm/s`), pressure (`bar`), and voltage (`V`) channels shown in the Live Sensor Monitoring simulator and optional prediction inputs are **clearly labeled simulated demonstration data**.

### Manual Dataset Download Fallback

If automatic download from UCI fails due to offline/firewall restrictions:
1. Download `ai4i2020.csv` from the official UCI repository link above.
2. Open the **Dataset Management** page in the web app and upload the CSV via **Option 2: Manual CSV Upload**, or save it directly to `data/raw/ai4i2020.csv`.

---

## 7. Data Preprocessing & Leakage Prevention

- **Validation:** Verifies required columns, numeric coercion, binary target integrity, and minimum row count.
- **Cleaning:** Removes exact duplicates and duplicate `UDI` rows, imputes missing numeric sensor values with training medians, normalizes product `Type`, and filters physically invalid sensor readings (e.g., `RPM <= 0`).
- **Strict Anti-Leakage Guard:** Identifiers (`UDI`, `Product ID`), the target (`Machine failure`), and failure mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are **strictly excluded** from model input features `X`.

---

## 8. Feature Engineering

Four domain-grounded physical features are engineered deterministically for both training and single-record inference:

| Feature | Formula / Definition | Engineering Rationale |
|---|---|---|
| `temp_diff_k` | `Process temperature [K] - Air temperature [K]` | Thermal gradient and heat dissipation load |
| `mechanical_power_w` | `Torque [Nm] * (Rotational speed [rpm] * 2π / 60)` | Instantaneous shaft mechanical power in Watts |
| `torque_wear_product` | `Torque [Nm] * Tool wear [min]` | Combined cutting stress and accumulated wear |
| `speed_torque_ratio` | `Rotational speed [rpm] / max(Torque [Nm], 0.001)` | Operating speed-to-load regime indicator |

---

## 9. ML Algorithms & Model Evaluation

Candidate models trained on an 80/20 **stratified** split with class-imbalance handling and 3-fold stratified `GridSearchCV` optimizing **PR-AUC**:

1. **Logistic Regression** (`class_weight="balanced"`) — linear baseline
2. **Random Forest Classifier** (`class_weight="balanced_subsample"`)
3. **XGBoost Classifier** (`scale_pos_weight = neg / pos`)

The top candidate by held-out test **PR-AUC** is wrapped with `CalibratedClassifierCV (method="sigmoid")` so output probabilities are well-calibrated, and serialized via `joblib` (`data/models/active_model.joblib`) along with feature names, preprocessing pipeline, metrics, version tag, and training date. The web app loads the serialized model directly without retraining on startup.

---

## 10. Prediction Workflow & Anomaly Detection

- **Failure Prediction Engine:** Validates sensor inputs, applies the saved preprocessing + engineered feature pipeline, computes calibrated failure probability, maps it to configurable risk categories (`Low <20%`, `Moderate 20–50%`, `High 50–75%`, `Critical >=75%` — application display thresholds), computes local **SHAP** contributions (framed as model behavior, not proof of physical causation), and emits rule-based inspection suggestions (framed as suggested actions, not confirmed diagnoses).
- **Anomaly Detection (Isolation Forest):** Trained separately on scaled numeric sensor features to flag statistically unusual operating patterns (`Normal` vs `Anomalous`, plus anomaly score). **An anomaly is not automatically a machine failure**, and this distinction is enforced throughout the UI.

---

## 11. Website Functionality (10 Pages)

1. **Overview Dashboard** — Live database KPIs, health & prediction distributions, sensor trends, machine cards, recent alerts, and a clean empty state when no machines exist.
2. **Live Sensor Monitoring** — Reproducible seeded simulator across 6 operating profiles with Start, Pause, Stop, Reset, Single Step, real-time Plotly charts, and automatic DB/alert persistence.
3. **Failure Prediction** — Interactive single-machine inference with °C/K unit toggle, SHAP feature impact chart, Isolation Forest status, and suggested actions.
4. **Machine Management** — Persistent CRUD for industrial machines, sensor/prediction histories, and maintenance activity logging.
5. **Maintenance Alerts** — Deduplicated alert queue with `Open`, `Acknowledged`, and `Resolved` workflow transitions.
6. **Sensor Analytics** — Filterable multi-machine Plotly distributions, trends, correlation heatmap, abnormality frequency, and CSV export.
7. **Model Performance** — Confusion matrix, ROC curve, PR curve, candidate model comparison, feature importances, model version history, and admin retraining.
8. **Historical Records** — Searchable prediction logs, side-by-side record comparison, CSV export, and maintenance history.
9. **Dataset Management** — Automatic UCI download, manual CSV upload validation, cleaning summary, EDA charts, and feature engineering audit.
10. **Settings** — Persistent configuration of risk thresholds and sensor operating limits.

---

## 12. Database Architecture

SQLite (`data/database/predictive_maintenance.db`) with 8 normalized tables, foreign keys (`ON DELETE CASCADE`), indexes, and atomic transactions:

- `machines`
- `sensor_readings`
- `predictions`
- `maintenance_records`
- `alerts`
- `model_versions`
- `dataset_info`
- `application_settings`

---

## 13. Windows Installation & Run Commands

```bat
cd intelligent-predictive-maintenance
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

If `streamlit` or `pip` executables are restricted by Windows policy, invoke via Python module syntax:

```bat
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m streamlit run app.py
```

---

## 14. Testing Instructions

```bat
venv\Scripts\python.exe -m pytest -v
```

---

## 15. Limitations & Future Improvements

- **No Remaining Useful Life (RUL) Date Prediction:** UCI AI4I 2020 is a cross-sectional tabular benchmark without run-to-failure timestamps, so the system reports statistical failure risk rather than predicting an exact failure calendar date.
- **Simulated Extended Channels:** Vibration, pressure, and voltage are simulated demonstration streams; integrating real PLC/OPC-UA or MQTT edge telemetry would enable training directly on those channels.
- **Future Enhancements:** Multi-horizon survival/RUL modeling on time-to-failure datasets (e.g., NASA C-MAPSS), role-based authentication, and automated email/webhook alert dispatch.
