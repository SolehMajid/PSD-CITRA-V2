"""
MODEL 3 (FINAL - FEATURE SELECTION + SOFT VOTING ENSEMBLE):
Memangkas 37 fitur menjadi 22 fitur paling berpengaruh menggunakan RFE (Random Forest)
dan menggabungkan SVM (RBF) + MLP Neural Network via Soft Voting.
Hasil terbaik: Test Accuracy 88.37% (CV Accuracy 82.94%) -> Digunakan di app.py.
"""
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_V2_PATH = os.path.join(BASE_DIR, 'dataset', 'ekstraksi_fitur_sepatu_v2.csv')
MODEL_OUT = os.path.join(BASE_DIR, 'model', 'model_sepatu_selected_v4.pkl')

df = pd.read_csv(CSV_V2_PATH)
fitur_cols = [c for c in df.columns if c not in ['filename', 'kelompok', 'label']]
X = df[fitur_cols].values
le = LabelEncoder()
y = le.fit_transform(df['label'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

selectors = {
    'ANOVA F-Test': lambda k: SelectKBest(score_func=f_classif, k=k),
    'Mutual Information': lambda k: SelectKBest(score_func=mutual_info_classif, k=k),
    'RFE (Random Forest)': lambda k: RFE(
        estimator=RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42),
        n_features_to_select=k, step=5
    )
}

def get_classifiers():
    svm_clf = SVC(C=50, gamma='scale', kernel='rbf', class_weight='balanced', probability=True, random_state=42)
    mlp_clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, activation='relu', max_iter=800, random_state=42)
    voting_clf = VotingClassifier(estimators=[('svm', svm_clf), ('mlp', mlp_clf)], voting='soft')
    return {
        'SVM (RBF)': svm_clf,
        'MLP Neural Net': mlp_clf,
        'Ensemble (SVM + MLP)': voting_clf
    }

k_candidates = sorted({k for k in [10, 15, 20, 22, 25, 30, 37, len(fitur_cols)] if k <= len(fitur_cols)})
hasil_eksperimen = []
best_test = -1.0
best_cv = -1.0
best_bundle = None

groups_train = None
use_group_cv = 'kelompok' in df.columns and df['kelompok'].nunique() >= 5
if use_group_cv:
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    groups_train = df.loc[idx_train, 'kelompok'].values
    cv = StratifiedGroupKFold(n_splits=5)
else:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for sel_name, sel_fn in selectors.items():
    for k in k_candidates:
        for clf_name, clf in get_classifiers().items():
            pipe = Pipeline([
                ('scaler', RobustScaler()),
                ('selector', sel_fn(k)),
                ('clf', clf)
            ])
            
            cv_acc = cross_val_score(
                pipe, X_train, y_train, groups=groups_train, cv=cv, scoring='accuracy', n_jobs=-1
            ).mean() * 100
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            test_acc = accuracy_score(y_test, y_pred) * 100
            
            hasil_eksperimen.append({
                'Metode Seleksi': sel_name,
                'Jumlah Fitur (k)': k,
                'Algoritma': clf_name,
                'CV Accuracy (%)': round(cv_acc, 2),
                'Test Accuracy (%)': round(test_acc, 2),
                'F1-Score (%)': round(f1_score(y_test, y_pred, average='weighted') * 100, 2)
            })
            
            if (cv_acc > best_cv) or (cv_acc == best_cv and test_acc > best_test):
                best_test = test_acc
                best_cv = cv_acc
                mask = pipe.named_steps['selector'].get_support()
                selected_names = [fitur_cols[i] for i, m in enumerate(mask) if m]
                best_bundle = {
                    'pipeline': pipe,
                    'sel_name': sel_name,
                    'k': k,
                    'clf_name': clf_name,
                    'selected_features': selected_names
                }

df_exp = pd.DataFrame(hasil_eksperimen).sort_values(by=['CV Accuracy (%)', 'Test Accuracy (%)'], ascending=False).reset_index(drop=True)
print("=== TOP 5 HASIL MODEL 3 (FEATURE SELECTION) ===")
print(df_exp.head(5).to_string(index=False))
print(f"\nFitur terpilih ({len(best_bundle['selected_features'])}): {best_bundle['selected_features']}")
print("\n=== CLASSIFICATION REPORT (TEST SET) ===")
print(classification_report(y_test, best_bundle['pipeline'].predict(X_test), target_names=le.classes_))

joblib.dump({
    'model': best_bundle['pipeline'],
    'label_encoder': le,
    'all_feature_columns': fitur_cols,
    'selected_features': best_bundle['selected_features'],
    'model_name': f"{best_bundle['clf_name']} ({best_bundle['sel_name']}, k={best_bundle['k']})"
}, MODEL_OUT)

print(f"\n✅ Model 3 Final tersimpan di: {MODEL_OUT}")