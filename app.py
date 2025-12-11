from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# --- CONFIG: LOAD MODELS ---
# Kita tambahkan print agar terlihat di terminal saat aplikasi start
print("🔄 Memuat model AI yang sudah dituning...")

try:
    rf_model = joblib.load('model_rf.pkl')
    svm_model = joblib.load('model_svm.pkl')
    encoders = joblib.load('encoders.pkl')
    scaler = joblib.load('scaler.pkl')
    acc_info = joblib.load('acc_info.pkl') # Berisi akurasi, presisi, recall, f1
    print("✅ Semua model berhasil dimuat! Siap memprediksi.")
except FileNotFoundError:
    print("❌ Error: File model tidak ditemukan. Pastikan sudah menjalankan 'python train_model.py'!")
except Exception as e:
    print(f"❌ Error lain: {e}")

# --- FUNGSI BANTUAN: SARAN KESEHATAN ---
def get_suggestion(prob):
    if prob > 50:
        return "⚠️ PERINGATAN: Deteksi risiko tinggi. Segera konsultasikan ke dokter saraf/jantung. Kurangi konsumsi garam/gula, hindari stres, dan stop merokok."
    else:
        return "✅ BAGUS: Pertahankan gaya hidup Anda! Tetap olahraga rutin 30 menit/hari, makan sayur, dan istirahat yang cukup."

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    
    if request.method == 'POST':
        try:
            # 1. Ambil Input User dari Form HTML
            data = {
                'age': float(request.form['age']),
                'avg_glucose_level': float(request.form['avg_glucose_level']),
                'bmi': float(request.form['bmi']),
                'gender': request.form['gender'],
                'hypertension': int(request.form['hypertension']),
                'heart_disease': int(request.form['heart_disease']),
                'ever_married': request.form['ever_married'],
                'work_type': request.form['work_type'],
                'Residence_type': request.form['Residence_type'],
                'smoking_status': request.form['smoking_status']
            }

            # 2. Preprocessing (Encoding & Scaling)
            # Urutan list ini HARUS SAMA PERSIS dengan urutan kolom saat training!
            raw_input = [
                encoders['gender'].transform([data['gender']])[0],
                data['age'],
                data['hypertension'],
                data['heart_disease'],
                encoders['ever_married'].transform([data['ever_married']])[0],
                encoders['work_type'].transform([data['work_type']])[0],
                encoders['Residence_type'].transform([data['Residence_type']])[0],
                data['avg_glucose_level'],
                data['bmi'],
                encoders['smoking_status'].transform([data['smoking_status']])[0]
            ]
            
            # Ubah ke array 2D dan Scaling
            input_scaled = scaler.transform(np.array([raw_input]))

            # 3. Prediksi & Logika
            
            # --- Random Forest ---
            rf_prob = rf_model.predict_proba(input_scaled)[0][1] * 100
            if rf_prob > 50:
                rf_label = 'Berisiko Stroke'
                rf_class = 'danger'
            else:
                rf_label = 'Aman / Normal'
                rf_class = 'success'
            
            # --- SVM ---
            svm_prob = svm_model.predict_proba(input_scaled)[0][1] * 100
            if svm_prob > 50:
                svm_label = 'Berisiko Stroke'
                svm_class = 'danger'
            else:
                svm_label = 'Aman / Normal'
                svm_class = 'success'

            # 4. Bungkus Hasil untuk dikirim ke HTML
            result = {
                'rf': {
                    'label': rf_label,
                    'prob': round(rf_prob, 2),
                    'metrics': acc_info['rf'], # Mengirim metrics (Acc, Prec, Rec, F1)
                    'class': rf_class,
                    'suggestion': get_suggestion(rf_prob)
                },
                'svm': {
                    'label': svm_label,
                    'prob': round(svm_prob, 2),
                    'metrics': acc_info['svm'], # Mengirim metrics (Acc, Prec, Rec, F1)
                    'class': svm_class,
                    'suggestion': get_suggestion(svm_prob)
                }
            }

        except Exception as e:
            print(f"Error saat prediksi: {e}")

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)