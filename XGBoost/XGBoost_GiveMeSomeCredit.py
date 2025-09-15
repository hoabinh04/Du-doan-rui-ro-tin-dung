import os
import warnings
warnings.filterwarnings("ignore")

import multiprocessing
multiprocessing.set_start_method("spawn", force=True)  # for macOS compatibility
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pprint import pprint
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay, precision_recall_curve
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import joblib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS  # Thêm để hỗ trợ CORS

# Optional: shap for explainability (may be slow)
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

# -----------------------
# CONFIG
# -----------------------
SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Lấy đường dẫn tuyệt đối của file
DATA_FILE = os.path.join(BASE_DIR, "cs-training.csv")   # Đường dẫn tới file dữ liệu
OUT_DIR = os.path.join(BASE_DIR, "output_model")        # Thư mục lưu mô hình
os.makedirs(OUT_DIR, exist_ok=True)
RANDOM_SEARCH_ITERS = 30
N_JOBS_CV = -1
CV_FOLDS = 4
MODEL_FILE = os.path.join(OUT_DIR, "xgb_final_model.joblib")
PREPROCESSOR_FILE = os.path.join(OUT_DIR, "preprocessor.joblib")

# Kiểm tra file mô hình và bộ tiền xử lý
train_model = not (os.path.exists(MODEL_FILE) and os.path.exists(PREPROCESSOR_FILE))

# -----------------------
# 1) Load data (robust)
# -----------------------
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"File {DATA_FILE} not found. Please place cs-training.csv in the same directory as this script.")
print("Loading data:", DATA_FILE)
df = pd.read_csv(DATA_FILE)

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

if "SeriousDlqin2yrs" in df.columns:
    df = df.rename(columns={"SeriousDlqin2yrs": "TARGET"})
elif "TARGET" not in df.columns:
    raise ValueError("Couldn't find target column (SeriousDlqin2yrs or TARGET). Check CSV.")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# -----------------------
# 2) Quick EDA
# -----------------------
print("\n-- Target distribution --")
print(df["TARGET"].value_counts(dropna=False))
print("\n-- Missing values (top) --")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\n-- Basic stats (numeric) --")
display_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(df[display_cols].describe().T)

if "age" in df.columns:
    print("\nAge min/max:", df["age"].min(), df["age"].max())

# -----------------------
# 3) Data cleaning decisions (careful)
# -----------------------
if "age" in df.columns:
    df["age"] = df["age"].clip(lower=18, upper=100)

n_dup = df.duplicated().sum()
if n_dup > 0:
    print(f"Found {n_dup} duplicated rows. Dropping duplicates.")
    df = df.drop_duplicates()

# -----------------------
# 4) Feature / target split
# -----------------------
X = df.drop(columns=["TARGET"])
y = df["TARGET"].astype(int)

feature_names = X.columns.tolist()
print("\nFeature count:", len(feature_names))

# -----------------------
# 5) Train/validation/test split (stratified)
# -----------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.10, stratify=y_train_full, random_state=SEED
)

print("\nShapes:")
print("  X_train:", X_train.shape)
print("  X_val:  ", X_val.shape)
print("  X_test: ", X_test.shape)

# -----------------------
# 6) Preprocessing pipeline (numeric only)
# -----------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

if train_model:
    numeric_pipeline.fit(X_train)
    joblib.dump(numeric_pipeline, PREPROCESSOR_FILE)
else:
    numeric_pipeline = joblib.load(PREPROCESSOR_FILE)

X_train_proc = numeric_pipeline.transform(X_train)
X_val_proc   = numeric_pipeline.transform(X_val)
X_test_proc  = numeric_pipeline.transform(X_test)
X_train_full_proc = numeric_pipeline.transform(X_train_full)

# -----------------------
# 7) Class imbalance handling
# -----------------------
n_pos = y_train_full.sum()
n_neg = len(y_train_full) - n_pos
scale_pos_weight = 30 * (n_neg / max(1, n_pos))
print(f"\nClass counts (train_full): pos={n_pos}, neg={n_neg}, scale_pos_weight={scale_pos_weight:.3f}")

# -----------------------
# 8) Baseline XGBoost (quick)
# -----------------------
final_clf = None
if train_model:
    print("\nTraining baseline XGBoost (quick)...")
    base_clf = XGBClassifier(
        objective="binary:logistic",
        use_label_encoder=False,
        eval_metric="auc",
        n_jobs=1,
        random_state=SEED,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight
    )

    base_clf.fit(X_train_proc, y_train)
    yval_proba = base_clf.predict_proba(X_val_proc)[:, 1]
    print("Baseline ROC-AUC on val:", roc_auc_score(y_val, yval_proba))

    # -----------------------
    # 9) Hyperparameter search (RandomizedSearchCV)
    # -----------------------
    param_dist = {
        "n_estimators": [100, 200, 400, 800],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
        "gamma": [0, 0.1, 0.5, 1],
        "reg_alpha": [0, 0.1, 1],
        "reg_lambda": [1, 5, 10]
    }

    print("\nStarting RandomizedSearchCV (this may take a while)...")
    est = XGBClassifier(
        objective="binary:logistic",
        use_label_encoder=False,
        eval_metric="auc",
        n_jobs=1,
        random_state=SEED,
        scale_pos_weight=scale_pos_weight
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rand = RandomizedSearchCV(
        estimator=est,
        param_distributions=param_dist,
        n_iter=RANDOM_SEARCH_ITERS,
        scoring="roc_auc",
        cv=cv,
        verbose=2,
        random_state=SEED,
        n_jobs=N_JOBS_CV
    )

    rand.fit(X_train_full_proc, y_train_full)

    print("\nRandom search best score (CV AUC):", rand.best_score_)
    print("Best params:")
    pprint(rand.best_params_)

    best_params = rand.best_params_
    best_params["use_label_encoder"] = False
    best_params["objective"] = "binary:logistic"
    best_params["random_state"] = SEED
    best_params["n_jobs"] = 1
    best_params["scale_pos_weight"] = scale_pos_weight

    # -----------------------
    # 10) Final training with early stopping (using X_train_full vs X_val)
    # -----------------------
    print("\nFinal training with early stopping (using validation set)...")
    final_clf = XGBClassifier(**best_params)
    final_clf.set_params(scale_pos_weight=scale_pos_weight, n_estimators=800)

    final_clf.fit(
        X_train_full_proc, y_train_full,
        eval_set=[(X_val_proc, y_val)]
    )

    # -----------------------
    # 11) Evaluation on test set
    # -----------------------
    y_test_proba = final_clf.predict_proba(X_test_proc)[:, 1]
    y_test_pred = (y_test_proba >= 0.5).astype(int)

    precision, recall, thresholds = precision_recall_curve(y_test, y_test_proba)

    optimal_threshold = 0.998
    y_test_pred_adjusted = (y_test_proba >= optimal_threshold).astype(int)

    optimal_idx = np.searchsorted(thresholds, optimal_threshold, side='right') - 1
    if optimal_idx >= 0 and optimal_idx < len(precision):
        print(f"Ngưỡng thủ công: {optimal_threshold:.3f}")
        print(f"Precision tại ngưỡng thủ công: {precision[optimal_idx]:.2f}")
        print(f"Recall tại ngưỡng thủ công: {recall[optimal_idx]:.2f}")
    else:
        print(f"Ngưỡng {optimal_threshold} vượt quá phạm vi, dùng ngưỡng tối đa")
        optimal_threshold = thresholds.max()
        y_test_pred_adjusted = (y_test_proba >= optimal_threshold).astype(int)
        optimal_idx = -1

    roc = roc_auc_score(y_test, y_test_proba)
    print("\nFinal Test ROC-AUC:", roc)
    print("\nClassification report (threshold=0.5 - ban đầu):")
    print(classification_report(y_test, y_test_pred))
    print("\nClassification report (threshold=optimal):")
    print(classification_report(y_test, y_test_pred_adjusted))

    cm = confusion_matrix(y_test, y_test_pred_adjusted)
    print("Confusion matrix với ngưỡng tối ưu:\n", cm)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix (Optimal Threshold)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_optimal.png"))
    plt.show()

    RocCurveDisplay.from_predictions(y_test, y_test_proba)
    plt.title("ROC curve - Final model")
    plt.tight_layout()
    plt.show()

    # -----------------------
    # 12) Feature importance (clean)
    # -----------------------
    imp = final_clf.feature_importances_
    feat_imp = pd.Series(imp, index=feature_names).sort_values(ascending=False)
    print("\nTop features by importance:")
    print(feat_imp.head(20))

    plt.figure(figsize=(8,6))
    feat_imp.head(15).plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top 15 feature importances (XGBoost)")
    plt.tight_layout()
    plt.show()

    # -----------------------
    # 13) SHAP explainability (optional)
    # -----------------------
    if _HAS_SHAP:
        print("\nComputing SHAP values (may take time)...")
        explainer = shap.TreeExplainer(final_clf)
        shap_values = explainer.shap_values(X_test_proc)
        shap.summary_plot(shap_values, features=X_test_proc, feature_names=feature_names, show=True)
        topf = feat_imp.index[0]
        print("Top feature:", topf)
        shap.dependence_plot(topf, shap_values, X_test_proc, feature_names=feature_names, show=True)
    else:
        print("\nshap not installed or failed to import. To enable SHAP, pip install shap and run again.")

    # -----------------------
    # 14) Save artifacts
    # -----------------------
    print("\nSaving model and preprocessor to", OUT_DIR)
    joblib.dump(final_clf, MODEL_FILE)
    joblib.dump(numeric_pipeline, PREPROCESSOR_FILE)
    pd.Series(feature_names).to_csv(os.path.join(OUT_DIR, "feature_names.csv"), index=False)
    joblib.dump(best_params, os.path.join(OUT_DIR, "best_params.joblib"))

    print("Done. Artifacts:")
    print(" -", MODEL_FILE)
    print(" -", PREPROCESSOR_FILE)
    print(" -", os.path.join(OUT_DIR, "feature_names.csv"))
    print(" -", os.path.join(OUT_DIR, "best_params.joblib"))

# Tải mô hình nếu đã tồn tại
if not train_model:
    print("\nLoading existing model and preprocessor...")
    if not os.path.exists(MODEL_FILE) or not os.path.exists(PREPROCESSOR_FILE):
        raise FileNotFoundError("Model or preprocessor files not found. Please run with train_model=True first.")
    final_clf = joblib.load(MODEL_FILE)
    numeric_pipeline = joblib.load(PREPROCESSOR_FILE)

# -----------------------
# 15) Flask API and Template
# -----------------------
app = Flask(__name__)
CORS(app)  # Bật CORS để cho phép truy cập từ giao diện

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    return '', 204  # Trả về mã 204 No Content để bỏ qua lỗi favicon

@app.route('/predict', methods=['POST'])
def predict():
    if final_clf is None:
        return jsonify({'error': 'Model not loaded. Please train or load model first.'}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        input_data = np.array([
            data.get('RevolvingUtilizationOfUnsecuredLines', 0),
            data.get('age', 0),
            data.get('NumberOfTime30_59DaysPastDueNotWorse', 0),
            data.get('DebtRatio', 0),
            data.get('MonthlyIncome', 0),
            data.get('NumberOfOpenCreditLinesAndLoans', 0),
            data.get('NumberOfTimes90DaysLate', 0),
            data.get('NumberRealEstateLoansOrLines', 0),
            data.get('NumberOfTime60_89DaysPastDueNotWorse', 0),
            data.get('NumberOfDependents', 0)
        ]).reshape(1, -1)

        processed_data = numeric_pipeline.transform(input_data)
        prediction = final_clf.predict_proba(processed_data)
        return jsonify({
            'probability_class0': float(prediction[0][0]),
            'probability_class1': float(prediction[0][1])
        })
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)