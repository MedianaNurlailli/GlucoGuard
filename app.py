"""
GlucoGuard AI — Flask Backend
Serves the web UI and provides ML prediction API endpoints.
"""
import os
import json
import uuid
import numpy as np
import joblib
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'saved_models')
DOCTORS_FILE = os.path.join(BASE_DIR, 'doctors.json')

app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = 'glucoguard-ai-secret-key-2026'

# ---------------------------------------------------------------------------
# Load ML Models (once at startup)
# ---------------------------------------------------------------------------
rf_baseline = joblib.load(os.path.join(MODEL_DIR, 'rf_baseline.joblib'))
rf_pso = joblib.load(os.path.join(MODEL_DIR, 'rf_pso.joblib'))
feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.joblib'))
pso_feature_names = joblib.load(os.path.join(MODEL_DIR, 'pso_feature_names.joblib'))
pso_mask = joblib.load(os.path.join(MODEL_DIR, 'pso_mask.joblib'))

print(f"[OK] Baseline model loaded  — {len(feature_names)} features")
print(f"[OK] PSO model loaded       — {len(pso_feature_names)} features")

# Feature metadata for the assessment form
SYMPTOM_FEATURES = [
    {'key': 'Polyuria',          'label': 'Polyuria',                   'desc': 'Sering buang air kecil secara berlebihan'},
    {'key': 'Polydipsia',        'label': 'Polydipsia',                 'desc': 'Rasa haus berlebihan yang tidak normal'},
    {'key': 'sudden weight loss', 'label': 'Penurunan Berat Badan',     'desc': 'Penurunan berat badan secara mendadak'},
    {'key': 'weakness',          'label': 'Kelemahan Tubuh',            'desc': 'Merasa lemah dan tidak bertenaga'},
    {'key': 'Polyphagia',        'label': 'Polyphagia',                 'desc': 'Nafsu makan berlebihan'},
    {'key': 'Genital thrush',    'label': 'Infeksi Jamur Genital',      'desc': 'Infeksi jamur pada area genital'},
    {'key': 'visual blurring',   'label': 'Penglihatan Kabur',          'desc': 'Pandangan menjadi kabur atau buram'},
    {'key': 'Itching',           'label': 'Gatal-gatal',                'desc': 'Rasa gatal pada kulit'},
    {'key': 'Irritability',      'label': 'Iritabilitas',               'desc': 'Mudah marah atau gelisah'},
    {'key': 'delayed healing',   'label': 'Penyembuhan Lambat',         'desc': 'Luka yang lambat sembuh'},
    {'key': 'partial paresis',   'label': 'Paresis Parsial',            'desc': 'Kelemahan atau kelumpuhan sebagian otot'},
    {'key': 'muscle stiffness',  'label': 'Kekakuan Otot',              'desc': 'Otot terasa kaku dan tegang'},
    {'key': 'Alopecia',          'label': 'Alopecia',                   'desc': 'Kerontokan rambut yang tidak normal'},
    {'key': 'Obesity',           'label': 'Obesitas',                   'desc': 'Kelebihan berat badan signifikan'},
]

# Model comparison data from the pipeline results (tabel_hasil.csv)
MODEL_COMPARISON = [
    {'method': 'Baseline (No FS)', 'features': 16, 'cv_acc': 0.9735, 'test_acc': 0.9904, 'precision': 0.9906, 'recall': 0.9904, 'f1': 0.9904, 'time': 9.60},
    {'method': 'SFS',              'features': 14, 'cv_acc': 0.9663, 'test_acc': 1.0000, 'precision': 1.0000, 'recall': 1.0000, 'f1': 1.0000, 'time': 61.93},
    {'method': 'SBS',              'features': 14, 'cv_acc': 0.9736, 'test_acc': 0.9712, 'precision': 0.9732, 'recall': 0.9712, 'f1': 0.9713, 'time': 51.98},
    {'method': 'PSO',              'features': 13, 'cv_acc': 0.9736, 'test_acc': 0.9904, 'precision': 0.9906, 'recall': 0.9904, 'f1': 0.9904, 'time': 26.89},
]

# ---------------------------------------------------------------------------
# Helpers — Doctor Storage (JSON file)
# ---------------------------------------------------------------------------
def _load_doctors():
    if os.path.exists(DOCTORS_FILE):
        with open(DOCTORS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def _save_doctors(data):
    with open(DOCTORS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# Seed a default doctor account if none exist
if not os.path.exists(DOCTORS_FILE):
    _save_doctors({
        'DOC001': {
            'name': 'Dr. Admin',
            'email': 'admin@glucoguard.com',
            'password_hash': generate_password_hash('admin123'),
            'created_at': datetime.now().isoformat()
        }
    })
    print("[OK] Default doctor account created — ID: DOC001 / Password: admin123")

# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/dashboard')
def dashboard_page():
    return render_template('dashboard.html', comparison=MODEL_COMPARISON)

@app.route('/assessment')
def assessment_page():
    return render_template('assessment.html', symptoms=SYMPTOM_FEATURES)

@app.route('/result')
def result_page():
    return render_template('result.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login_page'))

# ---------------------------------------------------------------------------
# API — Authentication
# ---------------------------------------------------------------------------
@app.post('/api/register')
def api_register():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'Data tidak valid'}), 400

    doc_id   = (data.get('doctor_id') or '').strip()
    name     = (data.get('name') or '').strip()
    email    = (data.get('email') or '').strip()
    password = (data.get('password') or '')

    if not all([doc_id, name, email, password]):
        return jsonify({'error': 'Semua field wajib diisi'}), 400
    if len(password) < 6:
        return jsonify({'error': 'Password minimal 6 karakter'}), 400

    doctors = _load_doctors()
    if doc_id in doctors:
        return jsonify({'error': 'Nomor ID Dokter sudah terdaftar'}), 409

    doctors[doc_id] = {
        'name': name,
        'email': email,
        'password_hash': generate_password_hash(password),
        'created_at': datetime.now().isoformat()
    }
    _save_doctors(doctors)

    session['doctor_id'] = doc_id
    session['doctor_name'] = name

    return jsonify({'message': 'Registrasi berhasil', 'doctor_id': doc_id, 'name': name})

@app.post('/api/login')
def api_login():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'Data tidak valid'}), 400

    doc_id   = (data.get('doctor_id') or '').strip()
    password = (data.get('password') or '')

    if not doc_id or not password:
        return jsonify({'error': 'ID dan Password wajib diisi'}), 400

    doctors = _load_doctors()
    doctor = doctors.get(doc_id)

    if not doctor or not check_password_hash(doctor['password_hash'], password):
        return jsonify({'error': 'ID atau Password salah'}), 401

    session['doctor_id'] = doc_id
    session['doctor_name'] = doctor['name']

    return jsonify({'message': 'Login berhasil', 'doctor_id': doc_id, 'name': doctor['name']})

# ---------------------------------------------------------------------------
# API — ML Prediction
# ---------------------------------------------------------------------------
@app.post('/api/predict')
def api_predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'Data tidak valid'}), 400

    try:
        method = data.get('method', 'pso')  # 'baseline' or 'pso'

        # Build feature vector in the exact order the model expects
        feature_values = []
        for fname in feature_names:
            if fname == 'Age':
                age = float(data.get('Age', 0))
                if age < 1 or age > 120:
                    return jsonify({'error': 'Usia harus antara 1-120 tahun'}), 400
                feature_values.append(age)
            elif fname == 'Gender':
                gender = data.get('Gender', 'Male')
                feature_values.append(1.0 if gender == 'Male' else 0.0)
            else:
                val = data.get(fname, 'No')
                feature_values.append(1.0 if val == 'Yes' else 0.0)

        X_input = np.array([feature_values])

        # Select model and apply feature mask
        if method == 'pso':
            X_input = X_input[:, pso_mask]
            model = rf_pso
            used_features = pso_feature_names
            model_label = 'PSO (Particle Swarm Optimization)'
        else:
            model = rf_baseline
            used_features = feature_names
            model_label = 'Baseline (All Features)'

        # Predict
        prediction = int(model.predict(X_input)[0])
        probabilities = model.predict_proba(X_input)[0]

        # Feature importance
        importances = model.feature_importances_
        importance_dict = {fname: round(float(imp), 4)
                          for fname, imp in zip(used_features, importances)}
        # Sort by importance descending
        importance_sorted = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))

        # Collect selected symptoms for the result page
        selected_symptoms = []
        for fname in feature_names:
            if fname not in ['Age', 'Gender'] and data.get(fname, 'No') == 'Yes':
                label = fname
                for sym in SYMPTOM_FEATURES:
                    if sym['key'] == fname:
                        label = sym['label']
                        break
                selected_symptoms.append(label)

        result = {
            'prediction': 'Positive' if prediction == 1 else 'Negative',
            'risk_level': 'Tinggi' if prediction == 1 else 'Rendah',
            'probability_positive': round(float(probabilities[1]) * 100, 2),
            'probability_negative': round(float(probabilities[0]) * 100, 2),
            'method': method,
            'method_label': model_label,
            'features_used': len(used_features),
            'feature_importance': importance_sorted,
            'timestamp': datetime.now().isoformat(),
            'patient_name': data.get('patient_name', 'N/A'),
            'patient_age': data.get('Age', 'N/A'),
            'patient_gender': data.get('Gender', 'N/A'),
            'patient_symptoms': selected_symptoms,
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

# ---------------------------------------------------------------------------
# API — Model Info
# ---------------------------------------------------------------------------
@app.get('/api/model-info')
def api_model_info():
    return jsonify({
        'models': MODEL_COMPARISON,
        'total_features': len(feature_names),
        'feature_names': feature_names,
        'pso_features': pso_feature_names,
        'pso_removed': [f for f in feature_names if f not in pso_feature_names],
        'dataset_size': 520
    })

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  GlucoGuard AI — Server Starting")
    print("  http://localhost:5000")
    print("  Default Login: DOC001 / admin123")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
