import os, joblib, sqlite3, hashlib, secrets
from datetime import datetime
from functools import wraps
from collections import Counter
from flask import (Flask, render_template, request, redirect, url_for, session, flash, g, jsonify)
import numpy as np
import pandas as pd

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATABASE   = os.path.join(BASE_DIR, 'cineai.db')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'rf_model.pkl')
LE_PATH    = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')

app = Flask(__name__)
app.secret_key = 'cineai-secret-key-2025'

# ── DB ─────────────────────────────────────────
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.after_request
def add_header(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "-1"
    return response

@app.teardown_appcontext
def close_db(e):
    db = g.pop('db', None)
    if db: db.close()

def init_db():
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT UNIQUE NOT NULL,
            email      TEXT UNIQUE NOT NULL,
            password   TEXT NOT NULL,
            is_admin   INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER REFERENCES users(id),
            movie_name  TEXT,
            genre       TEXT NOT NULL,
            budget      REAL NOT NULL,
            imdb_rating REAL NOT NULL,
            runtime     INTEGER NOT NULL,
            prediction  TEXT NOT NULL,
            confidence  REAL NOT NULL,
            prob_hit    REAL DEFAULT 0,
            prob_avg    REAL DEFAULT 0,
            prob_flop   REAL DEFAULT 0,
            created_at  TEXT DEFAULT (datetime('now'))
        );
    """)
    if not db.execute("SELECT id FROM users WHERE username='DK'").fetchone():
        db.execute("INSERT INTO users (username,email,password,is_admin) VALUES (?,?,?,1)",
                   ('DK','DK@cineai.com', hash_pw('DK1836')))
    db.commit()
    db.close()

def hash_pw(pw):
    return hashlib.sha256(f'cineai2025{pw}'.encode()).hexdigest()

# ── MODEL ───────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LE_PATH):
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        le    = joblib.load(LE_PATH)
        return model, le
    except:
        return None, None

MODEL, LE = load_model()

GENRES = ['Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary',
          'Drama', 'Fantasy', 'History', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller']

def predict(movie_name, genre, budget, imdb, runtime):
    if MODEL is None:
        score = float(imdb)*10 + float(budget)/1e7
        label = 'Hit' if score>80 else ('Average' if score>50 else 'Flop')
        c = round(min(92, 55+score*0.4), 1)
        return label, c, {'Hit':c if label=='Hit' else 8,'Average':c if label=='Average' else 12,'Flop':c if label=='Flop' else 8}

    # Create input DataFrame — pipeline expects these exact columns
    input_df = pd.DataFrame([{
        'movie_name':  movie_name,
        'genre':       genre,
        'budget':      float(budget),
        'imdb_rating': float(imdb),
        'runtime':     float(runtime)
    }])

    try:
        # MODEL.predict() already returns the decoded string label
        # e.g. 'Hit', 'Average', 'Flop'  — DO NOT call LE.inverse_transform on it
        y_pred = MODEL.predict(input_df)[0]
        label  = str(y_pred)   # already a string like 'Hit'

        y_probs = MODEL.predict_proba(input_df)[0]

        # classes_ from the pipeline's last step
        try:
            classes = MODEL.classes_
        except AttributeError:
            # imblearn Pipeline — get classes from the final estimator
            classes = MODEL.named_steps['model'].classes_

        # classes may be integers (0,1,2) — map them via LE if available
        if LE is not None and hasattr(LE, 'classes_'):
            class_names = list(LE.classes_)   # ['Average','Flop','Hit']
        else:
            class_names = [str(c) for c in classes]

        probs = {str(name): round(float(p)*100, 1)
                 for name, p in zip(class_names, y_probs)}
        conf  = round(float(max(y_probs))*100, 1)

        return label, conf, probs

    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback; traceback.print_exc()
        return "Unknown", 0, {}

# ── AUTH HELPERS ────────────────────────────────
def login_required(f):
    @wraps(f)
    def dec(*a,**kw):
        if 'user_id' not in session:
            flash('Please log in first.','error')
            return redirect(url_for('login'))
        return f(*a,**kw)
    return dec

def admin_required(f):
    @wraps(f)
    def dec(*a,**kw):
        if not session.get('is_admin'):
            flash('Admin access required.','error')
            return redirect(url_for('index'))
        return f(*a,**kw)
    return dec

def get_current_user():
    if 'user_id' not in session:
        return None
    return get_db().execute("SELECT * FROM users WHERE id=?",(session['user_id'],)).fetchone()

@app.context_processor
def ctx():
    return dict(current_user=get_current_user(), now=datetime.now(), session=session)

# ── ROUTES ──────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

# ── REGISTER ────────────────────────────────────
@app.route('/register', methods=['GET','POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        u = request.form.get('username','').strip()
        e = request.form.get('email','').strip()
        p = request.form.get('password','')
        if not u or not e or not p:
            flash('All fields required.','error')
        elif len(p) < 6:
            flash('Password min 6 characters.','error')
        else:
            try:
                db = get_db()
                db.execute("INSERT INTO users (username,email,password) VALUES (?,?,?)",
                           (u, e, hash_pw(p)))
                db.commit()
                user = db.execute("SELECT * FROM users WHERE username=?",(u,)).fetchone()
                session['user_id']  = user['id']
                session['username'] = u
                session['is_admin'] = False
                flash(f'Welcome to CineAI, {u}!','success')
                return redirect(url_for('dashboard'))
            except sqlite3.IntegrityError:
                flash('Username or email already exists.','error')
    return render_template('register.html')

# ── LOGIN ────────────────────────────────────────
@app.route('/login', methods=['GET','POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        u    = request.form.get('username','').strip()
        p    = request.form.get('password','')
        role = request.form.get('role','user')
        if not u or not p:
            flash('Please fill in all fields.','error')
            return render_template('login.html')
        db   = get_db()
        user = db.execute("SELECT * FROM users WHERE username=? AND password=?",
                          (u, hash_pw(p))).fetchone()
        if not user:
            flash('Invalid username or password.','error')
            return render_template('login.html')
        if role == 'admin' and not user['is_admin']:
            flash('You do not have admin privileges.','error')
            return render_template('login.html')
        session['user_id']  = user['id']
        session['username'] = user['username']
        session['is_admin'] = bool(user['is_admin'])
        flash(f"Welcome back, {user['username']}!",'success')
        return redirect(url_for('admin') if (role=='admin' and user['is_admin']) else url_for('dashboard'))
    return render_template('login.html')

# ── LOGOUT ───────────────────────────────────────
@app.route('/logout')
def logout():
    session.clear()
    flash('Signed out successfully.','info')
    return redirect(url_for('index'))

# ── DASHBOARD ────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    db   = get_db()
    rows = db.execute(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC",
        (session['user_id'],)
    ).fetchall()
    stats = dict(
        total    = len(rows),
        hits     = sum(1 for r in rows if r['prediction']=='Hit'),
        flops    = sum(1 for r in rows if r['prediction']=='Flop'),
        averages = sum(1 for r in rows if r['prediction']=='Average'),
        recent   = rows[:5]
    )
    return render_template('dashboard.html', stats=stats)

# ── PREDICT ──────────────────────────────────────
@app.route('/predict', methods=['GET','POST'])
def predict_page():
    result = session.pop('predict_result', None)
    if request.method == 'POST':
        movie_name = request.form.get('movie_name','').strip()
        genre      = request.form.get('genre','').strip()
        braw       = request.form.get('budget','0')
        iraw       = request.form.get('imdb_rating','7')
        rraw       = request.form.get('runtime','110')
        errors  = []
        if genre not in GENRES: errors.append('Select a valid genre.')
        try:    budget = float(braw); assert budget > 0
        except: budget = 0; errors.append('Enter a valid budget.')
        try:    imdb = float(iraw); assert 1 <= imdb <= 10
        except: imdb = 7; errors.append('IMDb rating must be 1–10.')
        try:    runtime = int(float(rraw)); assert 60 <= runtime <= 240
        except: runtime = 110; errors.append('Runtime must be 60–240 min.')
        if errors:
            for e in errors: flash(e,'error')
        else:
            label, conf, probs = predict(movie_name, genre, budget, imdb, runtime)
            if 'user_id' in session:
                db = get_db()
                db.execute("""INSERT INTO predictions
                    (user_id,movie_name,genre,budget,imdb_rating,runtime,prediction,confidence,prob_hit,prob_avg,prob_flop)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (session['user_id'], movie_name, genre, budget, imdb, runtime, label, conf,
                     probs.get('Hit',0), probs.get('Average',0), probs.get('Flop',0)))
                db.commit()
            session['predict_result'] = dict(prediction=label, confidence=conf, probabilities=probs,
                                             movie_name=movie_name, genre=genre, budget=budget, imdb_rating=imdb, runtime=runtime)
            return redirect(url_for('predict_page'))
    return render_template('predict.html', genres=GENRES, result=result, form=request.form if request.method=='POST' else {})

# ── HISTORY ──────────────────────────────────────
@app.route('/history')
@login_required
def history():
    db   = get_db()
    rows = db.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC",
                      (session['user_id'],)).fetchall()
    stats = dict(total=len(rows),
                 hits=sum(1 for r in rows if r['prediction']=='Hit'),
                 flops=sum(1 for r in rows if r['prediction']=='Flop'),
                 averages=sum(1 for r in rows if r['prediction']=='Average'))
    return render_template('history.html', predictions=rows, stats=stats)

# ── PREDICTION DETAIL ────────────────────────────
@app.route('/prediction/<int:pid>')
@login_required
def prediction_detail(pid):
    p = get_db().execute("SELECT * FROM predictions WHERE id=? AND user_id=?",
                         (pid, session['user_id'])).fetchone()
    if not p:
        flash('Not found.','error')
        return redirect(url_for('history'))
    return render_template('prediction_detail.html', p=p)

# ── PROFILE ──────────────────────────────────────
@app.route('/profile', methods=['GET','POST'])
@login_required
def profile():
    db   = get_db()
    user = db.execute("SELECT * FROM users WHERE id=?",(session['user_id'],)).fetchone()
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'update_info':
            em = request.form.get('email','').strip()
            if not em: flash('Email required.','error')
            else:
                try:
                    db.execute("UPDATE users SET email=? WHERE id=?",(em,session['user_id']))
                    db.commit(); flash('Profile updated.','success')
                except sqlite3.IntegrityError:
                    flash('Email already in use.','error')
        elif action == 'change_password':
            curr = request.form.get('current_password','')
            newp = request.form.get('new_password','')
            conf = request.form.get('confirm_password','')
            if not db.execute("SELECT id FROM users WHERE id=? AND password=?",
                              (session['user_id'], hash_pw(curr))).fetchone():
                flash('Current password incorrect.','error')
            elif len(newp) < 6:
                flash('New password min 6 characters.','error')
            elif newp != conf:
                flash('Passwords do not match.','error')
            else:
                db.execute("UPDATE users SET password=? WHERE id=?",(hash_pw(newp),session['user_id']))
                db.commit(); flash('Password changed.','success')
        return redirect(url_for('profile'))
    rows  = db.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC",
                       (session['user_id'],)).fetchall()
    stats = dict(total=len(rows),
                 hits=sum(1 for r in rows if r['prediction']=='Hit'),
                 flops=sum(1 for r in rows if r['prediction']=='Flop'),
                 averages=sum(1 for r in rows if r['prediction']=='Average'),
                 recent=rows[:5])
    return render_template('profile.html', user=user, stats=stats)

# ── ADMIN ────────────────────────────────────────
@app.route('/admin')
@login_required
@admin_required
def admin():
    db    = get_db()
    users = db.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
    preds = db.execute("""SELECT p.*, u.username FROM predictions p
                          LEFT JOIN users u ON p.user_id=u.id
                          ORDER BY p.created_at DESC""").fetchall()
    hits     = sum(1 for p in preds if p['prediction']=='Hit')
    flops    = sum(1 for p in preds if p['prediction']=='Flop')
    averages = len(preds) - hits - flops
    genre_counts = dict(Counter(p['genre'] for p in preds).most_common(10))
    return render_template('admin.html',
        users=users, all_predictions=preds,
        total_users=len(users), total_predictions=len(preds),
        hits=hits, flops=flops, averages=averages,
        genre_counts=genre_counts)

@app.route('/admin/delete_user/<int:uid>', methods=['POST'])
@login_required
@admin_required
def delete_user(uid):
    if uid == session.get('user_id'):
        flash("Cannot delete your own account.",'error')
        return redirect(url_for('admin'))
    db = get_db()
    db.execute("DELETE FROM predictions WHERE user_id=?",(uid,))
    db.execute("DELETE FROM users WHERE id=?",(uid,))
    db.commit()
    flash('User deleted.','success')
    return redirect(url_for('admin'))

@app.route('/admin/delete_prediction/<int:pid>', methods=['POST'])
@login_required
@admin_required
def delete_prediction(pid):
    get_db().execute("DELETE FROM predictions WHERE id=?",(pid,))
    get_db().execute("SELECT 1")  # flush
    get_db().connection if hasattr(get_db(),'connection') else None
    db = get_db(); db.execute("DELETE FROM predictions WHERE id=?",(pid,)); db.commit()
    flash('Deleted.','success')
    return redirect(url_for('admin'))

@app.route('/admin/toggle_admin/<int:uid>', methods=['POST'])
@login_required
@admin_required
def toggle_admin(uid):
    if uid == session.get('user_id'):
        flash("Cannot change your own role.",'error')
        return redirect(url_for('admin'))
    db   = get_db()
    user = db.execute("SELECT is_admin FROM users WHERE id=?",(uid,)).fetchone()
    if user:
        db.execute("UPDATE users SET is_admin=? WHERE id=?",(0 if user['is_admin'] else 1, uid))
        db.commit()
        flash('Role updated.','success')
    return redirect(url_for('admin'))

# ── API ──────────────────────────────────────────
@app.route('/api/predict', methods=['POST'])
def api_predict():
    d = request.get_json(force=True, silent=True) or {}
    try:
        label, conf, probs = predict(d.get('movie_name', 'Unknown'), d['genre'], d['budget'], d['imdb_rating'], d['runtime'])
        return jsonify(prediction=label, confidence=conf, probabilities=probs)
    except Exception as e:
        return jsonify(error=str(e)), 400

# ── ERROR PAGES ──────────────────────────────────
@app.errorhandler(404)
def e404(e): return render_template('404.html'), 404

@app.errorhandler(500)
def e500(e): return render_template('500.html'), 500

# ── BOOT ─────────────────────────────────────────
if __name__ == '__main__':
    with app.app_context():
        init_db()
    app.run(debug=True, port=5000)