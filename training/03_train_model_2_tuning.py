"""
MODEL 2 (FEATURE ENGINEERING + HYPERPARAMETER TUNING):
Menggunakan 37 fitur (RGB + HSV + Multi-Distance GLCM + Edge Orientation Geometry)
dengan RobustScaler dan GridSearchCV.
Hasil terbaik: MLP Neural Net & SVM (Tuned) dengan Test Accuracy 83.72%.
"""
import os
import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_V2_PATH = os.path.join(BASE_DIR, 'dataset', 'ekstraksi_fitur_sepatu_v2.csv')
MODEL_OUT = os.path.join(BASE_DIR, 'model', 'model_sepatu_tuned_v2.pkl')

df = pd.read_csv(CSV_V2_PATH)
fitur_cols = [c for c in df.columns if c not in ['filename', 'kelompok', 'label']]
X = df[fitur_cols].values
le = LabelEncoder()
y = le.fit_transform(df['label'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grids = {
    'SVM (Tuned)': (
        Pipeline([('scaler', RobustScaler()), ('clf', SVC(probability=True, random_state=42))]),
        {'clf__C': [0.5, 1, 5, 10, 25, 50], 'clf__gamma': ['scale', 'auto', 0.01, 0.05], 'clf__kernel': ['rbf', 'poly']}
    ),
    'MLP Neural Net (Tuned)': (
        Pipeline([('scaler', RobustScaler()), ('clf', MLPClassifier(max_iter=1500, random_state=42))]),
        {'clf__hidden_layer_sizes': [(64,), (128, 64), (64, 32)], 'clf__alpha': [0.001, 0.01, 0.1, 1.0], 'clf__activation': ['relu', 'tanh']}
    ),
    'Extra Trees (Tuned)': (
        Pipeline([('scaler', RobustScaler()), ('clf', ExtraTreesClassifier(random_state=42))]),
        {'clf__n_estimators': [200, 400], 'clf__max_depth': [None, 10, 20], 'clf__min_samples_split': [2, 5]}
    )
}

hasil = []
best_estimators = {}

for name, (pipe, grid) in param_grids.items():
    search = GridSearchCV(pipe, grid, cv=cv, scoring='accuracy', n_jobs=-1)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    best_estimators[name] = best_model
    
    y_pred = best_model.predict(X_test)
    hasil.append({
        'Algoritma': name,
        'Best CV Accuracy (%)': round(search.best_score_ * 100, 2),
        'Test Accuracy (%)': round(accuracy_score(y_test, y_pred) * 100, 2),
        'F1-Score (%)': round(f1_score(y_test, y_pred, average='weighted') * 100, 2)
    })

df_tuned = pd.DataFrame(hasil).sort_values(by=['Test Accuracy (%)', 'Best CV Accuracy (%)'], ascending=False).reset_index(drop=True)
print("=== HASIL MODEL 2 (TUNED) ===")
print(df_tuned.to_string(index=False))

juara = df_tuned.loc[0, 'Algoritma']
joblib.dump({
    'model': best_estimators[juara],
    'label_encoder': le,
    'feature_columns': fitur_cols,
    'model_name': f"Model 2 Tuned - {juara}"
}, MODEL_OUT)
print(f"\n✅ Model 2 tersimpan di: {MODEL_OUT}")