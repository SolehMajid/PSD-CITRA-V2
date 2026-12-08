"""
MODEL 1 (BASELINE):
Membandingkan 8 algoritma klasifikasi menggunakan 16 fitur dasar (RGB + GLCM jarak 1).
Hasil terbaik: SVM (RBF Kernel) dengan Test Accuracy 79.07%.
"""
import os
import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, 'dataset', 'ekstraksi_fitur_sepatu.csv')
MODEL_OUT = os.path.join(BASE_DIR, 'model', 'model_sepatu_baseline_v1.pkl')

df = pd.read_csv(CSV_PATH)
fitur_cols = [c for c in df.columns if c not in ['filename', 'kelompok', 'label']]
X = df[fitur_cols].values
le = LabelEncoder()
y = le.fit_transform(df['label'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    'SVM (RBF Kernel)': Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42))]),
    'Random Forest': Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=200, random_state=42))]),
    'Extra Trees': Pipeline([('scaler', StandardScaler()), ('clf', ExtraTreesClassifier(n_estimators=200, random_state=42))]),
    'XGBoost': Pipeline([('scaler', StandardScaler()), ('clf', XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42, eval_metric='logloss'))]),
    'Gradient Boosting': Pipeline([('scaler', StandardScaler()), ('clf', GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=42))]),
    'KNN': Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier(n_neighbors=5, weights='distance'))]),
    'MLP Neural Network': Pipeline([('scaler', StandardScaler()), ('clf', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42))]),
    'Logistic Regression': Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil = []
trained = {}

for nama, pipe in models.items():
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='accuracy').mean() * 100
    pipe.fit(X_train, y_train)
    trained[nama] = pipe
    
    t0 = time.perf_counter()
    y_pred = pipe.predict(X_test)
    ms_img = ((time.perf_counter() - t0) * 1000) / len(X_test)
    
    hasil.append({
        'Algoritma': nama,
        'CV Accuracy (%)': round(cv_acc, 2),
        'Test Accuracy (%)': round(accuracy_score(y_test, y_pred) * 100, 2),
        'F1-Score (%)': round(f1_score(y_test, y_pred, average='weighted') * 100, 2),
        'Inferensi (ms)': round(ms_img, 4)
    })

df_hasil = pd.DataFrame(hasil).sort_values(by=['Test Accuracy (%)', 'CV Accuracy (%)'], ascending=False).reset_index(drop=True)
print("=== HASIL MODEL 1 (BASELINE) ===")
print(df_hasil.to_string(index=False))

juara = df_hasil.loc[0, 'Algoritma']
joblib.dump({
    'model': trained[juara],
    'label_encoder': le,
    'feature_columns': fitur_cols,
    'model_name': f"Model 1 Baseline - {juara}"
}, MODEL_OUT)
print(f"\n✅ Model 1 tersimpan di: {MODEL_OUT}")