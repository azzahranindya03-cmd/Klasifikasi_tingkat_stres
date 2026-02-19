from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# === 1. Lokasi folder model ===
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "model")

# === 2. Load model dan scaler ===
try:
    rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))
    nb_model = joblib.load(os.path.join(MODEL_DIR, 'nb_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    models_loaded = True
    print("✅ Model Random Forest, Naive Bayes, dan Scaler berhasil dimuat.")
except Exception as e:
    print(f"❌ Error saat memuat model: {e}")
    models_loaded = False
    rf_model = None
    nb_model = None
    scaler = None

# === 3. Label kelas ===
STRESS_LABELS = {
    0: 'Low',
    1: 'Moderate',
    2: 'High'
}

# === Rekomendasi berdasarkan tingkat stres ===
STRESS_RECOMMENDATIONS = {
    0: [
        'Mempertahankan pola hidup sehat',
        'Mempertahankan pola belajar dan waktu istirahat yang seimbang',
        'Melakukan aktivitas fisik ringan secara rutin',
        'Kontak dengan alam (relaksasi mental)',
        'Aktivitas relaksasi ringan'
    ],
    1: [
        'Mengembangkan mekanisme koping adaptif',
        'Mengendalikan diri',
        'Berpikir dan bersikap positif',
        'Adaptasi terhadap tekanan akademik',
        'Regulasi emosi',
        'Melakukan teknik relaksasi ringan (misalnya peregangan atau meditasi singkat)'
    ],
    2: [
        'Mencari bantuan profesional',
        'Terapi Kognitif Perilaku (CBT)',
        'Terapi Psikoanalisis',
        'Terapi Dukungan, mencari dukungan sosial dari keluarga atau teman terdekat',
        'Pendampingan psikologis atau mengikuti program atau layanan kesehatan mental yang tersedia secara profesional'
    ]
}

# === 4. Halaman utama ===
@app.route('/')
def index():
    return render_template('index.html', models_loaded=models_loaded)

# === 5. Endpoint prediksi ===
@app.route('/predict', methods=['POST'])
def predict():
    if not models_loaded:
        return jsonify({
            'error': 'Models not loaded. Pastikan file rf_model.pkl, nb_model.pkl, dan scaler.pkl ada di folder model/.'
        }), 500
    
    try:
        # Ambil inputan dari form
        study_hours = float(request.form['study_hours'])
        extracurricular_hours = float(request.form['extracurricular_hours'])
        sleep_hours = float(request.form['sleep_hours'])
        social_hours = float(request.form['social_hours'])
        physical_activity_hours = float(request.form['physical_activity_hours'])
        gpa = float(request.form['gpa'])
        method = request.form['method']
        
        # Susun input ke numpy array
        input_data = np.array([[study_hours, extracurricular_hours, sleep_hours, social_hours, physical_activity_hours, gpa]])
        
        # Normalisasi
        input_scaled = scaler.transform(input_data)
        
        # Pilih model
        if method == 'random_forest':
            model = rf_model
            model_name = 'Random Forest'
        else:
            model = nb_model
            model_name = 'Naive Bayes'
        
        # Prediksi
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Hasil
        result = {
            'model': model_name,
            'prediction_label': STRESS_LABELS[prediction],
            'prediction_value': int(prediction),
            'probabilities': {
                 'Low': round(probabilities[0] * 100, 2),
                'Moderate': round(probabilities[1] * 100, 2),
                'High': round(probabilities[2] * 100, 2)
        },
        'recommendations': STRESS_RECOMMENDATIONS[prediction],
        'input_data': {
        'study_hours': study_hours,
        'extracurricular_hours': extracurricular_hours,
        'sleep_hours': sleep_hours,
        'social_hours': social_hours,
        'physical_activity_hours': physical_activity_hours,
        'gpa': gpa
    }
}

        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)