import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE # Library penyeimbang data
import joblib

# 1. Load Data & Cleaning
print("Membaca dataset...")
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

# Scale DULU sebelum split/smote
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data (80% latih, 20% ujian)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# --- LANGKAH BARU: SMOTE (PENYEIMBANG DATA) ---
print(f"Data latih sebelum SMOTE: {y_train.value_counts().to_dict()}")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"Data latih SETELAH SMOTE: {y_train_resampled.value_counts().to_dict()}")

# --- FUNGSI METRIK ---
def get_metrics(y_true, y_pred):
    return {
        'acc': round(accuracy_score(y_true, y_pred) * 100, 2),
        'prec': round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        'rec': round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        'f1': round(f1_score(y_true, y_pred, zero_division=0) * 100, 2)
    }

# 4. Latih Random Forest (Pakai data Resampled)
print("Melatih Random Forest...")
# class_weight='balanced' membantu model lebih fokus ke data minoritas
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced') 
rf_model.fit(X_train_resampled, y_train_resampled) # Latih pakai data hasil SMOTE
rf_pred = rf_model.predict(X_test) # Uji tetap pakai data asli (X_test)
rf_metrics = get_metrics(y_test, rf_pred)

# 5. Latih SVM (Pakai data Resampled)
print("Melatih SVM...")
svm_model = SVC(probability=True, random_state=42, class_weight='balanced')
svm_model.fit(X_train_resampled, y_train_resampled) # Latih pakai data hasil SMOTE
svm_pred = svm_model.predict(X_test) # Uji tetap pakai data asli (X_test)
svm_metrics = get_metrics(y_test, svm_pred)

print("-" * 30)
print(f"📊 RF Results: {rf_metrics}")
print(f"📊 SVM Results: {svm_metrics}")
print("-" * 30)

# 6. Simpan SEMUA File
joblib.dump(rf_model, 'model_rf.pkl')
joblib.dump(svm_model, 'model_svm.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(encoders, 'encoders.pkl')
metric_info = {'rf': rf_metrics, 'svm': svm_metrics}
joblib.dump(metric_info, 'acc_info.pkl')

print("✅ Selesai! Model sudah dilatih ulang dengan SMOTE.")