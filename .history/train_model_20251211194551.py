import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import joblib

# 1. Load Data & Cleaning
print("📂 Membaca dataset...")
df = pd.read_csv('stroke.csv')
df = df.drop(['id'], axis=1)
df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
imputer = SimpleImputer(strategy='mean')
df['bmi'] = imputer.fit_transform(df[['bmi']])

# 2. Encoding
encoders = {}
kolom_kategori = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
for col in kolom_kategori:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# 3. Split & Scaling
X = df.drop('stroke', axis=1)
y = df['stroke']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --- SMOTE (Penyeimbang Data) ---
print(f"📊 Data latih sebelum SMOTE: {y_train.value_counts().to_dict()}")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"📊 Data latih SETELAH SMOTE: {y_train_resampled.value_counts().to_dict()}")

# --- FUNGSI METRIK ---
def get_metrics(y_true, y_pred):
    return {
        'acc': round(accuracy_score(y_true, y_pred) * 100, 2),
        'prec': round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        'rec': round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        'f1': round(f1_score(y_true, y_pred, zero_division=0) * 100, 2)
    }

# ==============================================================================
# 🚀 BAGIAN UPDATE: HYPERPARAMETER TUNING (MENCARI SETTINGAN TERBAIK)
# ==============================================================================

print("\n🚀 Memulai Tuning Random Forest (Ini mungkin memakan waktu)...")
# Kita buat beberapa opsi settingan
param_grid_rf = {
    'n_estimators': [100, 200],     # Jumlah pohon
    'max_depth': [None, 10, 20],    # Kedalaman pohon
    'min_samples_split': [2, 5],    # Minimal sampel untuk membelah
    'class_weight': ['balanced']    # Wajib untuk data tidak seimbang
}
# GridSearch akan mencoba SEMUA kombinasi di atas
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, cv=3, scoring='recall', n_jobs=-1)
grid_rf.fit(X_train_resampled, y_train_resampled)

# Ambil model terbaik hasil pencarian
best_rf_model = grid_rf.best_estimator_
rf_pred = best_rf_model.predict(X_test)
rf_metrics = get_metrics(y_test, rf_pred)
print(f"✅ RF Terbaik ditemukan: {grid_rf.best_params_}")


print("\n🚀 Memulai Tuning SVM (Ini agak lama, mohon bersabar)...")
# Settingan untuk SVM
param_grid_svm = {
    'C': [0.1, 1, 10],              # Kekuatan regularisasi
    'gamma': ['scale', 'auto'],     # Kernel coefficient
    'kernel': ['rbf'],              # Tipe kernel
    'class_weight': ['balanced'],
    'probability': [True]           # Wajib True agar bisa hitung persentase
}
grid_svm = GridSearchCV(SVC(random_state=42), param_grid_svm, cv=3, scoring='recall', n_jobs=-1)
grid_svm.fit(X_train_resampled, y_train_resampled)

# Ambil model terbaik
best_svm_model = grid_svm.best_estimator_
svm_pred = best_svm_model.predict(X_test)
svm_metrics = get_metrics(y_test, svm_pred)
print(f"✅ SVM Terbaik ditemukan: {grid_svm.best_params_}")

# ==============================================================================

print("\n" + "="*40)
print(f"📊 HASIL AKHIR SETELAH TUNING:")
print(f"🌲 Random Forest : {rf_metrics}")
print(f"📈 SVM           : {svm_metrics}")
print("="*40)

# Simpan Model Terbaik
joblib.dump(best_rf_model, 'model_rf.pkl')
joblib.dump(best_svm_model, 'model_svm.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(encoders, 'encoders.pkl')
metric_info = {'rf': rf_metrics, 'svm': svm_metrics}
joblib.dump(metric_info, 'acc_info.pkl')

print("\n💾 Semua file berhasil disimpan! Jalankan app.py sekarang.")