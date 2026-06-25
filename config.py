"""
config.py — Centralized Application Configuration
Explainable AI for Medical Report and X-Ray Disease Diagnosis System
"""

import os

# ---------------------------------------------------------------------------
# Base Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ---------------------------------------------------------------------------
# Flask Configuration
# ---------------------------------------------------------------------------
SECRET_KEY = os.environ.get('FLASK_SECRET_KEY', 'super_secret_medical_xai_key_2026')
DEBUG = os.environ.get('FLASK_DEBUG', 'True').lower() == 'true'
HOST = os.environ.get('FLASK_HOST', '0.0.0.0')
PORT = int(os.environ.get('FLASK_PORT', 5000))
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# ---------------------------------------------------------------------------
# Upload / Storage Directories
# ---------------------------------------------------------------------------
UPLOAD_FOLDER   = os.path.join(BASE_DIR, 'static', 'uploads')
HEATMAP_FOLDER  = os.path.join(BASE_DIR, 'static', 'heatmaps')
MODELS_FOLDER   = os.path.join(BASE_DIR, 'models')
DATASET_FOLDER  = os.path.join(BASE_DIR, 'dataset', 'chest_xray')

# Ensure all required directories exist on startup
for _dir in [UPLOAD_FOLDER, HEATMAP_FOLDER, MODELS_FOLDER]:
    os.makedirs(_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# File Upload Restrictions
# ---------------------------------------------------------------------------
ALLOWED_IMAGE_EXTENSIONS  = {'png', 'jpg', 'jpeg'}
ALLOWED_REPORT_EXTENSIONS = {'pdf', 'txt', 'png', 'jpg', 'jpeg'}

# ---------------------------------------------------------------------------
# SQLite Database
# ---------------------------------------------------------------------------
SQLITE_DB_PATH = os.path.join(BASE_DIR, 'database.db')

# ---------------------------------------------------------------------------
# MySQL Database (Production)
# Set via environment variables or edit defaults below.
# ---------------------------------------------------------------------------
MYSQL_HOST     = os.environ.get('MYSQL_HOST', 'localhost')
MYSQL_PORT     = int(os.environ.get('MYSQL_PORT', 3306))
MYSQL_USER     = os.environ.get('MYSQL_USER', 'root')
MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '')
MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE', 'medical_ai_db')

# Set MYSQL_ENABLED=True to enable MySQL dual-write alongside SQLite
MYSQL_ENABLED  = os.environ.get('MYSQL_ENABLED', 'False').lower() == 'true'

# ---------------------------------------------------------------------------
# AI Model Paths
# ---------------------------------------------------------------------------
XRAY_MODEL_PATH  = os.path.join(MODELS_FOLDER, 'pneumonia_model.h5')
REPORT_MODEL_PATH = os.path.join(MODELS_FOLDER, 'report_model.pkl')

# Model Training Parameters
IMG_SIZE         = (224, 224)
BATCH_SIZE       = 32
EPOCHS           = 25
FINE_TUNE_EPOCHS = 10
LEARNING_RATE    = 1e-4
FINE_TUNE_LR     = 1e-5

# ---------------------------------------------------------------------------
# Explainable AI
# ---------------------------------------------------------------------------
GRADCAM_ALPHA = 0.65   # Weight for original image in overlay
GRADCAM_BETA  = 0.35   # Weight for heatmap in overlay

# ---------------------------------------------------------------------------
# Default Credentials (inserted once on first DB init)
# ---------------------------------------------------------------------------
DEFAULT_USERS = [
    # (username, email, plain_password, role)
    ('admin',   'admin@medicalxai.org',   'admin123',   'Admin'),
    ('doctor',  'doctor@medicalxai.org',  'doctor123',  'Doctor'),
    ('patient', 'patient@medicalxai.org', 'patient123', 'Patient'),
]
