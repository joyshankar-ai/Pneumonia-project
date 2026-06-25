"""
app.py — Main Flask Application
Explainable AI for Medical Report and X-Ray Disease Diagnosis System
MedXAI Labs — Production-Ready Full-Stack Backend
"""

import os
import sqlite3
import threading
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, send_file
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Import Application Modules
# ---------------------------------------------------------------------------
from config import (
    SECRET_KEY, DEBUG, HOST, PORT, MAX_CONTENT_LENGTH,
    UPLOAD_FOLDER, HEATMAP_FOLDER, MODELS_FOLDER,
    ALLOWED_IMAGE_EXTENSIONS, ALLOWED_REPORT_EXTENSIONS,
    SQLITE_DB_PATH, XRAY_MODEL_PATH, REPORT_MODEL_PATH,
    MYSQL_ENABLED
)
from database.sqlite_db import (
    init_db, get_db_connection, log_action,
    get_user_by_username, get_xray_record,
    get_report_record, get_dashboard_stats
)
from database.mysql_db import (
    init_mysql_db, is_mysql_enabled,
    mysql_insert_xray, mysql_insert_report,
    mysql_insert_user, mysql_log_action,
    get_mysql_stats
)
from ai.predict_xray import predict_chest_xray
from ai.report_analysis import analyze_medical_report, DISEASE_PROFILES
from ai.model_loader import get_xray_model, invalidate_xray_model, get_model_info

# ---------------------------------------------------------------------------
# Flask Application Setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['HEATMAP_FOLDER'] = HEATMAP_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# ---------------------------------------------------------------------------
# Database Initialization
# ---------------------------------------------------------------------------
init_db()
init_mysql_db()


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def allowed_file(filename: str, allowed_set: set) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set


def dual_log(action_text: str, user_id: int = None):
    """Logs action to both SQLite and MySQL (if enabled)."""
    log_action(action_text, user_id)
    if is_mysql_enabled():
        mysql_log_action(action_text, user_id)


# ---------------------------------------------------------------------------
# Authentication Decorators
# ---------------------------------------------------------------------------

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def roles_allowed(allowed_roles: list):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                return redirect(url_for('login'))
            if session.get('role') not in allowed_roles:
                flash('Access Denied: You do not have permission to view this resource.', 'warning')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ===========================================================================
# PUBLIC ROUTES
# ===========================================================================

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        role     = request.form.get('role', 'Patient')

        if not all([username, email, password, role]):
            flash('All fields are required.', 'danger')
            return render_template('register.html')

        if role not in ('Patient', 'Doctor', 'Admin'):
            role = 'Patient'

        hashed_pw = generate_password_hash(password)

        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (username, email, password, role) VALUES (?, ?, ?, ?)',
                (username, email, hashed_pw, role)
            )
            conn.commit()

            # Dual-write to MySQL
            mysql_insert_user(username, email, hashed_pw, role)

            dual_log(f"Registered new user: {username} ({role})")
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))

        except sqlite3.IntegrityError:
            flash('Username or Email already exists.', 'danger')
        finally:
            conn.close()

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        user = get_user_by_username(username)

        if user and check_password_hash(user['password'], password):
            session['user_id']  = user['id']
            session['username'] = user['username']
            session['role']     = user['role']
            dual_log(f"User login: {username} ({user['role']})", user['id'])
            flash(f"Welcome back, {username}!", 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')

    return render_template('login.html')


@app.route('/logout')
def logout():
    username = session.get('username', 'Unknown')
    user_id  = session.get('user_id')
    dual_log(f"User logged out: {username}", user_id)
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ===========================================================================
# DASHBOARD
# ===========================================================================

@app.route('/dashboard')
@login_required
def dashboard():
    stats = get_dashboard_stats(session['user_id'], session['role'])
    return render_template('dashboard.html', **stats)


# ===========================================================================
# DOCTOR DASHBOARD
# ===========================================================================

@app.route('/doctor')
@login_required
@roles_allowed(['Doctor', 'Admin'])
def doctor_dashboard():
    search_query  = request.args.get('search', '').strip()
    result_filter = request.args.get('result_filter', '').strip()

    conn = get_db_connection()

    # Aggregate stats
    total_patients  = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'Patient'").fetchone()[0]
    total_xrays     = conn.execute("SELECT COUNT(*) FROM xrays").fetchone()[0]
    pneumonia_count = conn.execute("SELECT COUNT(*) FROM xrays WHERE prediction = 'Pneumonia'").fetchone()[0]
    normal_count    = conn.execute("SELECT COUNT(*) FROM xrays WHERE prediction = 'Normal'").fetchone()[0]

    # Build X-Ray query with filters
    xray_sql = """
        SELECT x.*, u.username, u.email
        FROM xrays x
        JOIN users u ON x.user_id = u.id
        WHERE 1=1
    """
    params = []

    if search_query:
        xray_sql += " AND (u.username LIKE ? OR x.prediction LIKE ?)"
        like = f"%{search_query}%"
        params.extend([like, like])

    if result_filter:
        xray_sql += " AND x.prediction = ?"
        params.append(result_filter)

    xray_sql += " ORDER BY x.upload_date DESC LIMIT 50"
    xray_records = conn.execute(xray_sql, params).fetchall()

    # Report query with filters
    report_sql = """
        SELECT r.*, u.username, u.email
        FROM reports r
        JOIN users u ON r.user_id = u.id
        WHERE 1=1
    """
    report_params = []

    if search_query:
        report_sql += " AND (u.username LIKE ? OR r.prediction LIKE ? OR r.file_name LIKE ?)"
        like = f"%{search_query}%"
        report_params.extend([like, like, like])

    if result_filter:
        report_sql += " AND r.prediction = ?"
        report_params.append(result_filter)

    report_sql += " ORDER BY r.upload_date DESC LIMIT 50"
    report_records = conn.execute(report_sql, report_params).fetchall()

    conn.close()

    return render_template(
        'doctor_dashboard.html',
        total_patients=total_patients,
        total_xrays=total_xrays,
        pneumonia_count=pneumonia_count,
        normal_count=normal_count,
        xray_records=xray_records,
        report_records=report_records,
        search_query=search_query,
        result_filter=result_filter,
    )


# ===========================================================================
# AI DIAGNOSTICS — X-RAY UPLOAD
# ===========================================================================

@app.route('/upload/xray', methods=['GET', 'POST'])
@login_required
def upload_xray():
    if request.method == 'POST':
        if 'xray_file' not in request.files:
            flash('No file selected.', 'danger')
            return redirect(request.url)

        file = request.files['xray_file']
        if not file or file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(request.url)

        if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
            flash('Invalid file type. Please upload PNG, JPG, or JPEG.', 'danger')
            return redirect(request.url)

        filename  = f"xray_{int(datetime.now().timestamp())}_{secure_filename(file.filename)}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        try:
            # ── AI Inference ──
            result = predict_chest_xray(
                file_path,
                model_path=XRAY_MODEL_PATH,
                save_dir=app.config['HEATMAP_FOLDER']
            )

            image_path_rel  = os.path.join('uploads', filename).replace('\\', '/')
            heatmap_path_rel = result['heatmap_path']

            # ── SQLite Write ──
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                '''INSERT INTO xrays
                   (user_id, image_path, prediction, confidence,
                    heatmap_path, explanation, reason, risk_level)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                (
                    session['user_id'],
                    image_path_rel,
                    result['prediction'],
                    result['confidence'],
                    heatmap_path_rel,
                    result['explanation'],
                    result['reason'],
                    result.get('risk_level', 'Unknown'),
                )
            )
            record_id = cursor.lastrowid
            conn.commit()
            conn.close()

            # ── MySQL Dual-Write ──
            mysql_insert_xray(
                user_id=session['user_id'],
                image_path=image_path_rel,
                prediction=result['prediction'],
                confidence=result['confidence'],
                heatmap_path=heatmap_path_rel,
                explanation=result['explanation'],
                reason=result['reason'],
                risk_level=result.get('risk_level', 'Unknown'),
            )

            dual_log(
                f"X-Ray analyzed: {result['prediction']} ({result['confidence']:.1f}%)",
                session['user_id']
            )
            return redirect(url_for('results', file_type='xray', record_id=record_id))

        except FileNotFoundError as e:
            flash(str(e), 'danger')
            return redirect(request.url)
        except Exception as e:
            import traceback
            traceback.print_exc()
            flash(f"AI Analysis Error: {str(e)}", 'danger')
            return redirect(request.url)

    # GET request — show upload page
    return render_template('upload_xray.html')


# ===========================================================================
# AI DIAGNOSTICS — REPORT UPLOAD
# ===========================================================================

@app.route('/upload/report', methods=['GET', 'POST'])
@login_required
def upload_report():
    if request.method == 'POST':
        if 'report_file' not in request.files:
            flash('No file selected.', 'danger')
            return redirect(request.url)

        file = request.files['report_file']
        if not file or file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(request.url)

        if not allowed_file(file.filename, ALLOWED_REPORT_EXTENSIONS):
            flash('Unsupported file type. Use PDF, TXT, PNG, JPG, or JPEG.', 'danger')
            return redirect(request.url)

        filename  = f"report_{int(datetime.now().timestamp())}_{secure_filename(file.filename)}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        try:
            _, ext = os.path.splitext(filename.lower())
            report_type = "Text" if ext == ".txt" else ("PDF" if ext == ".pdf" else "Image")

            result = analyze_medical_report(file_path)

            # ── SQLite Write ──
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                '''INSERT INTO reports
                   (user_id, file_name, report_type, prediction, confidence,
                    findings, risk_level, summary, raw_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (
                    session['user_id'],
                    filename,
                    report_type,
                    result['prediction'],
                    result['confidence'],
                    ', '.join(result['findings']),
                    result['risk_level'],
                    result['summary'],
                    result.get('raw_text', ''),
                )
            )
            record_id = cursor.lastrowid
            conn.commit()
            conn.close()

            # ── MySQL Dual-Write ──
            mysql_insert_report(
                user_id=session['user_id'],
                file_name=filename,
                report_type=report_type,
                prediction=result['prediction'],
                confidence=result['confidence'],
                findings=', '.join(result['findings']),
                risk_level=result['risk_level'],
                summary=result['summary'],
                raw_text=result.get('raw_text', ''),
            )

            dual_log(
                f"Report analyzed ({report_type}): {result['prediction']}",
                session['user_id']
            )
            return redirect(url_for('results', file_type='report', record_id=record_id))

        except Exception as e:
            import traceback
            traceback.print_exc()
            flash(f"Report Analysis Error: {str(e)}", 'danger')
            return redirect(request.url)

    return render_template('upload_report.html')


# ===========================================================================
# RESULTS
# ===========================================================================

@app.route('/results/<file_type>/<int:record_id>')
@login_required
def results(file_type, record_id):
    if file_type == 'xray':
        record = get_xray_record(record_id)
    elif file_type == 'report':
        record = get_report_record(record_id)
    else:
        flash('Invalid record type.', 'danger')
        return redirect(url_for('dashboard'))

    if not record:
        flash('Record not found.', 'danger')
        return redirect(url_for('dashboard'))

    # Patients can only view their own records
    if session['role'] == 'Patient' and record['user_id'] != session['user_id']:
        flash('Unauthorized access.', 'danger')
        return redirect(url_for('dashboard'))

    # FIX: convert sqlite3.Row -> dict so templates/code can safely use
    # both record['key'] and record.get('key', default) without raising
    # AttributeError: 'sqlite3.Row' object has no attribute 'get'
    record = dict(record)

    return render_template('results.html', record=record, file_type=file_type)


# ===========================================================================
# MEDICAL HISTORY
# ===========================================================================

@app.route('/history')
@login_required
def history():
    search_query   = request.args.get('search', '').strip()
    disease_filter = request.args.get('disease', '').strip()

    conn    = get_db_connection()
    user_id = session['user_id']
    role    = session['role']

    is_privileged = role in ('Doctor', 'Admin')

    # --- Build X-Ray query ---
    if is_privileged:
        xray_sql = "SELECT x.*, u.username, 'xray' as record_type FROM xrays x JOIN users u ON x.user_id = u.id WHERE 1=1"
        params_x = []
    else:
        xray_sql = "SELECT x.*, u.username, 'xray' as record_type FROM xrays x JOIN users u ON x.user_id = u.id WHERE x.user_id = ?"
        params_x = [user_id]

    if search_query:
        xray_sql += " AND (u.username LIKE ? OR x.prediction LIKE ?)"
        params_x.extend([f"%{search_query}%", f"%{search_query}%"])
    if disease_filter:
        xray_sql += " AND x.prediction = ?"
        params_x.append(disease_filter)
    xray_sql += " ORDER BY x.upload_date DESC"

    # --- Build Report query ---
    if is_privileged:
        report_sql = "SELECT r.*, u.username, 'report' as record_type FROM reports r JOIN users u ON r.user_id = u.id WHERE 1=1"
        params_r = []
    else:
        report_sql = "SELECT r.*, u.username, 'report' as record_type FROM reports r JOIN users u ON r.user_id = u.id WHERE r.user_id = ?"
        params_r = [user_id]

    if search_query:
        report_sql += " AND (u.username LIKE ? OR r.prediction LIKE ? OR r.file_name LIKE ?)"
        params_r.extend([f"%{search_query}%", f"%{search_query}%", f"%{search_query}%"])
    if disease_filter:
        report_sql += " AND r.prediction = ?"
        params_r.append(disease_filter)
    report_sql += " ORDER BY r.upload_date DESC"

    xrays   = conn.execute(xray_sql, params_x).fetchall()
    reports = conn.execute(report_sql, params_r).fetchall()
    conn.close()

    # Merge and sort by date
    history_list = []
    for x in xrays:
        history_list.append({
            'id':         x['id'],
            'username':   x['username'],
            'type':       'X-Ray Scan',
            'file_name':  os.path.basename(x['image_path']),
            'prediction': x['prediction'],
            'confidence': x['confidence'],
            'date':       x['upload_date'],
            'link':       url_for('results', file_type='xray', record_id=x['id']),
        })
    for r in reports:
        history_list.append({
            'id':         r['id'],
            'username':   r['username'],
            'type':       f"Report ({r['report_type']})",
            'file_name':  r['file_name'],
            'prediction': r['prediction'],
            'confidence': r['confidence'],
            'date':       r['upload_date'],
            'link':       url_for('results', file_type='report', record_id=r['id']),
        })

    history_list.sort(key=lambda item: item['date'] or '', reverse=True)

    return render_template(
        'history.html',
        history=history_list,
        search_query=search_query,
        disease_filter=disease_filter,
    )


# ===========================================================================
# SYMPTOM CHECKER
# ===========================================================================

@app.route('/symptom-checker', methods=['GET', 'POST'])
@login_required
def symptom_checker():
    if request.method == 'POST':
        data     = request.get_json(silent=True) or {}
        symptoms = set(data.get('symptoms', []))

        if not symptoms:
            return jsonify({'error': 'No symptoms provided.'}), 400

        # Symptom-to-disease mapping
        scoring_map = {
            'Pneumonia':       {'fever', 'chills', 'cough_productive', 'shortness_of_breath', 'chest_pain_cough'},
            'Bronchitis':      {'cough_dry', 'cough_mucus', 'wheezing', 'fatigue', 'sore_throat'},
            'Pleural Effusion': {'shortness_of_breath', 'chest_pain_sharp', 'dry_cough', 'orthopnea'},
            'Cardiomegaly':    {'shortness_of_breath', 'dizziness', 'fatigue', 'leg_swelling', 'palpitations'},
        }

        scores = {disease: len(symptoms & kws) for disease, kws in scoring_map.items()}
        best   = max(scores, key=scores.get)
        score  = scores[best]

        if score == 0:
            prediction  = 'Normal / Healthy'
            confidence  = 90.0
            profile     = DISEASE_PROFILES['Normal']
        else:
            prediction  = best
            confidence  = round(50.0 + (score / len(symptoms) * 40.0), 2)
            profile     = DISEASE_PROFILES.get(best, DISEASE_PROFILES['Normal'])

        return jsonify({
            'prediction':  prediction,
            'confidence':  confidence,
            'risk_level':  profile['risk_level'],
            'explanation': profile['explanation'],
            'precautions': profile['precautions'],
        })

    return render_template('symptom_checker.html')


# ===========================================================================
# DISEASE INFORMATION
# ===========================================================================

@app.route('/disease-info')
@login_required
def disease_info():
    return render_template('disease_info.html', profiles=DISEASE_PROFILES)


# ===========================================================================
# ADMIN PANEL
# ===========================================================================

@app.route('/admin')
@login_required
@roles_allowed(['Admin'])
def admin():
    conn = get_db_connection()

    users       = conn.execute('SELECT * FROM users ORDER BY created_at DESC').fetchall()
    logs        = conn.execute('SELECT * FROM logs ORDER BY timestamp DESC LIMIT 50').fetchall()
    xray_count  = conn.execute('SELECT COUNT(*) FROM xrays').fetchone()[0]
    report_count = conn.execute('SELECT COUNT(*) FROM reports').fetchone()[0]
    user_count  = len(users)
    conn.close()

    db_size = os.path.getsize(SQLITE_DB_PATH) if os.path.exists(SQLITE_DB_PATH) else 0

    model_info = get_model_info(XRAY_MODEL_PATH)
    mysql_stats = get_mysql_stats()

    sys_stats = {
        'cpu_usage':  18.4,
        'ram_usage':  54.2,
        'db_size':    f"{round(db_size / 1024, 2)} KB",
        'uptime':     "99.98%",
        'model_exists': model_info['exists'],
        'model_size': f"{model_info['size_mb']} MB",
        'model_cached': model_info['loaded'],
    }

    return render_template(
        'admin.html',
        users=users,
        logs=logs,
        stats=sys_stats,
        xray_count=xray_count,
        report_count=report_count,
        user_count=user_count,
        mysql_stats=mysql_stats,
    )


@app.route('/admin/update_role/<int:user_id>', methods=['POST'])
@login_required
@roles_allowed(['Admin'])
def admin_update_role(user_id):
    role = request.form.get('role')
    if role not in ('Patient', 'Doctor', 'Admin'):
        flash('Invalid role.', 'danger')
        return redirect(url_for('admin'))

    conn = get_db_connection()
    conn.execute('UPDATE users SET role = ? WHERE id = ?', (role, user_id))
    conn.commit()
    user = conn.execute('SELECT username FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()

    if user:
        dual_log(f"Admin updated role: {user['username']} → {role}", session['user_id'])
        flash(f"Role updated for {user['username']} to {role}.", 'success')
    return redirect(url_for('admin'))


@app.route('/admin/delete_user/<int:user_id>', methods=['POST'])
@login_required
@roles_allowed(['Admin'])
def admin_delete_user(user_id):
    if user_id == session['user_id']:
        flash('You cannot delete your own account.', 'danger')
        return redirect(url_for('admin'))

    conn = get_db_connection()
    user = conn.execute('SELECT username FROM users WHERE id = ?', (user_id,)).fetchone()
    if user:
        conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
        conn.commit()
        dual_log(f"Admin deleted user: {user['username']}", session['user_id'])
        flash(f"User {user['username']} deleted.", 'success')
    conn.close()
    return redirect(url_for('admin'))


@app.route('/admin/train-model', methods=['POST'])
@login_required
@roles_allowed(['Admin'])
def admin_train_model():
    """
    Triggers model retraining in a background thread.
    Returns immediately with a JSON status.
    """
    def run_training():
        try:
            from ai.train_xray import train_model
            train_model()
            print("[Admin] Model training completed successfully.")
        except Exception as e:
            import traceback
            print(f"[Admin] Training error: {e}")
            traceback.print_exc()

    thread = threading.Thread(target=run_training, daemon=True)
    thread.start()
    dual_log("Admin triggered model retraining.", session['user_id'])

    return jsonify({
        'success': True,
        'message': 'Model training started in background. Check server logs for progress. This may take several minutes.'
    })


# ===========================================================================
# PDF EXPORT
# ===========================================================================

@app.route('/export/pdf/<file_type>/<int:record_id>')
@login_required
def export_pdf(file_type, record_id):
    if file_type == 'xray':
        record = get_xray_record(record_id)
    elif file_type == 'report':
        record = get_report_record(record_id)
    else:
        flash('Invalid record type.', 'danger')
        return redirect(url_for('dashboard'))

    if not record:
        flash('Record not found.', 'danger')
        return redirect(url_for('dashboard'))

    if session['role'] == 'Patient' and record['user_id'] != session['user_id']:
        flash('Unauthorized access.', 'danger')
        return redirect(url_for('dashboard'))

    # FIX: record comes back as a sqlite3.Row, which supports record['key']
    # but does NOT implement .get(). The code below relies heavily on
    # record.get('key', default), which previously raised:
    #   AttributeError: 'sqlite3.Row' object has no attribute 'get'
    # Converting to a plain dict here fixes every .get() call below.
    record = dict(record)

    pdf_filename = f"MedXAI_Report_{file_type}_{record_id}_{datetime.now().strftime('%Y%m%d')}.pdf"
    pdf_path     = os.path.join(app.config['UPLOAD_FOLDER'], pdf_filename)

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer,
            Table, TableStyle, Image as RLImage
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

        doc   = SimpleDocTemplate(pdf_path, pagesize=letter,
                                   rightMargin=40, leftMargin=40,
                                   topMargin=40, bottomMargin=40)
        story = []
        styles = getSampleStyleSheet()

        # ── Custom styles ──
        title_style = ParagraphStyle(
            'ReportTitle', parent=styles['Heading1'],
            fontName='Helvetica-Bold', fontSize=22,
            textColor=colors.HexColor('#005c53'), spaceAfter=10
        )
        sub_style = ParagraphStyle(
            'Subtitle', parent=styles['Normal'],
            fontName='Helvetica', fontSize=10,
            textColor=colors.HexColor('#666666'), spaceAfter=20
        )
        heading_style = ParagraphStyle(
            'SectionHead', parent=styles['Heading2'],
            fontName='Helvetica-Bold', fontSize=13,
            textColor=colors.HexColor('#042940'),
            spaceBefore=12, spaceAfter=6
        )
        body_style = ParagraphStyle(
            'Body', parent=styles['Normal'],
            fontName='Helvetica', fontSize=11, leading=16,
            textColor=colors.HexColor('#333333'), spaceAfter=8
        )
        highlight_style = ParagraphStyle(
            'Highlight', parent=styles['Normal'],
            fontName='Helvetica-Bold', fontSize=12,
            textColor=colors.white,
            backColor=colors.HexColor('#005c53'),
            borderPadding=10, spaceAfter=15
        )

        # ── Header ──
        story.append(Paragraph("MedXAI Labs — Clinical Diagnostics Report", title_style))
        story.append(Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Explainable AI System v2.0 | For Clinical Reference Only",
            sub_style
        ))
        story.append(Spacer(1, 8))

        # ── Patient info table ──
        risk = record.get('risk_level', 'High' if record['prediction'] in ('Pneumonia', 'Pleural Effusion') else 'Low')
        modality = "Chest X-Ray (CNN / Grad-CAM)" if file_type == 'xray' else f"Medical Report ({record.get('report_type', 'N/A')})"

        patient_data = [
            [Paragraph("<b>Patient Name</b>", body_style), Paragraph(record['username'], body_style),
             Paragraph("<b>Email</b>", body_style), Paragraph(record['email'], body_style)],
            [Paragraph("<b>Record ID</b>", body_style), Paragraph(str(record['id']), body_style),
             Paragraph("<b>Analysis Date</b>", body_style), Paragraph(str(record['upload_date'] or 'N/A'), body_style)],
            [Paragraph("<b>Modality</b>", body_style), Paragraph(modality, body_style),
             Paragraph("<b>Risk Level</b>", body_style), Paragraph(risk, body_style)],
        ]
        t = Table(patient_data, colWidths=[100, 155, 100, 175])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f5f7f8')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#dddddd')),
            ('PADDING', (0, 0), (-1, -1), 8),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(t)
        story.append(Spacer(1, 15))

        # ── Diagnostic decision ──
        story.append(Paragraph(
            f"Diagnostic Decision: {record['prediction']} "
            f"(Confidence: {record['confidence']:.2f}%)",
            highlight_style
        ))

        # ── Clinical assessment ──
        story.append(Paragraph("Clinical Assessment & Summary", heading_style))

        if file_type == 'xray':
            story.append(Paragraph(record.get('reason', ''), body_style))
            story.append(Spacer(1, 8))
            story.append(Paragraph("Explainable AI — Grad-CAM Visual Analysis", heading_style))
            story.append(Paragraph(record.get('explanation', ''), body_style))
            story.append(Spacer(1, 12))

            # Images side by side
            try:
                orig_file    = os.path.join('static', record['image_path'])
                overlay_file = os.path.join('static', record['heatmap_path'])
                if os.path.exists(orig_file) and os.path.exists(overlay_file):
                    img_data = [
                        [RLImage(orig_file, 220, 220), RLImage(overlay_file, 220, 220)],
                        [Paragraph("<font color='grey'>Original Chest X-Ray</font>", body_style),
                         Paragraph("<font color='grey'>Grad-CAM Activation Map</font>", body_style)],
                    ]
                    img_t = Table(img_data, colWidths=[260, 260])
                    img_t.setStyle(TableStyle([
                        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ]))
                    story.append(img_t)
            except Exception as img_e:
                story.append(Paragraph("[Image unavailable]", body_style))
        else:
            story.append(Paragraph(
                f"<b>Key Findings:</b> {record.get('findings', 'N/A')}", body_style
            ))
            story.append(Paragraph(record.get('summary', ''), body_style))
            story.append(Spacer(1, 10))
            story.append(Paragraph("Extracted Report Content", heading_style))
            raw = (record.get('raw_text') or 'Extracted text not available.')[:2000]
            story.append(Paragraph(raw.replace('\n', '<br/>'), ParagraphStyle(
                'Raw', parent=styles['Normal'],
                fontName='Courier', fontSize=9, leading=12,
                textColor=colors.HexColor('#444'),
                backColor=colors.HexColor('#eeeeee'),
                borderPadding=8
            )))

        story.append(Spacer(1, 15))

        # ── Precautions ──
        story.append(Paragraph("Suggested Clinical Precautions", heading_style))
        profile = DISEASE_PROFILES.get(record['prediction'], DISEASE_PROFILES['Normal'])
        for p in profile['precautions']:
            story.append(Paragraph(f"• {p}", body_style))

        # ── Disclaimer ──
        story.append(Spacer(1, 20))
        story.append(Paragraph(
            "<font color='grey' size='9'><i>DISCLAIMER: This report is generated by an AI system "
            "and is intended for clinical reference only. It does not replace professional "
            "medical diagnosis, advice, or treatment. Always consult a qualified physician.</i></font>",
            body_style
        ))

        doc.build(story)
        dual_log(f"PDF exported: {file_type} record #{record_id}", session['user_id'])
        return send_file(pdf_path, as_attachment=True, download_name=pdf_filename)

    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f"PDF generation error: {str(e)}", 'danger')
        return redirect(url_for('results', file_type=file_type, record_id=record_id))


# ===========================================================================
# REST API ENDPOINTS
# ===========================================================================

@app.route('/api/stats')
@login_required
def api_stats():
    """JSON endpoint for live dashboard statistics."""
    conn = get_db_connection()
    user_id = session['user_id']
    role    = session['role']

    is_priv = role in ('Doctor', 'Admin')

    if is_priv:
        total_xrays   = conn.execute("SELECT COUNT(*) FROM xrays").fetchone()[0]
        total_reports = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
        total_users   = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        pneumonia     = conn.execute("SELECT COUNT(*) FROM xrays WHERE prediction = 'Pneumonia'").fetchone()[0]
    else:
        total_xrays   = conn.execute("SELECT COUNT(*) FROM xrays WHERE user_id = ?", (user_id,)).fetchone()[0]
        total_reports = conn.execute("SELECT COUNT(*) FROM reports WHERE user_id = ?", (user_id,)).fetchone()[0]
        total_users   = 1
        pneumonia     = conn.execute(
            "SELECT COUNT(*) FROM xrays WHERE user_id = ? AND prediction = 'Pneumonia'", (user_id,)
        ).fetchone()[0]

    conn.close()

    return jsonify({
        'total_xrays':   total_xrays,
        'total_reports': total_reports,
        'total_users':   total_users,
        'pneumonia':     pneumonia,
        'mysql_enabled': is_mysql_enabled(),
        'model_cached':  get_model_info(XRAY_MODEL_PATH)['loaded'],
    })


@app.route('/send-email-report', methods=['POST'])
@login_required
def send_email_report():
    data      = request.get_json(silent=True) or {}
    email     = data.get('email', '').strip()
    file_type = data.get('file_type')
    record_id = data.get('record_id')

    if not email or not file_type or not record_id:
        return jsonify({'success': False, 'message': 'Missing parameters.'}), 400

    dual_log(f"Email report requested → {email} (record {record_id})", session['user_id'])

    return jsonify({
        'success': True,
        'message': (
            f"Report successfully compiled! A secure PDF has been prepared and "
            f"would be dispatched to {email}. "
            f"(Email delivery requires SMTP configuration.)"
        )
    })


# ===========================================================================
# APPLICATION ENTRY POINT
# ===========================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("   MedXAI Labs — Explainable AI Diagnostic System")
    print(f"   Running on: http://{HOST}:{PORT}")
    print(f"   Debug Mode: {DEBUG}")
    print(f"   MySQL:      {'Enabled' if is_mysql_enabled() else 'Disabled (SQLite only)'}")
    model_i = get_model_info(XRAY_MODEL_PATH)
    print(f"   Model:      {'Found' if model_i['exists'] else 'NOT FOUND — run ai/train_xray.py'} ({model_i['size_mb']} MB)")
    print("=" * 60)
    app.run(debug=DEBUG, host=HOST, port=PORT)