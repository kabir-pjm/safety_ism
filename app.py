import os
import numpy as np
import pandas as pd
from collections import deque
from flask import Flask, render_template, request, jsonify
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)

# ─────────────────────────────────────────
# GLOBALS
# ─────────────────────────────────────────
attack_rows = None
benign_rows = None
flood_rows = None
safe_rows = None

cyber_model = None
flood_model = None
cyber_acc = 0.0
flood_acc = 0.0
data_mode = "SYNTHETIC"

persistence_buffer = deque([0] * 6, maxlen=6)
window_history = []
window_counter = 0

# ─────────────────────────────────────────
# PART 1 — DATA LOADING
# ─────────────────────────────────────────

def load_iot23(path):
    """Load IoT-23 network traffic CSV. Returns (attack_rows, benign_rows) as numpy arrays.

    The file has 6M+ rows with benign traffic distributed non-uniformly, so we
    chunk-read until we collect enough of each class rather than using nrows.
    """
    CHUNK = 100_000
    MAX_EACH = 2500          # cap per class so training stays fast
    MIN_BENIGN_NEEDED = 500  # if we can't find this many, raise

    # ── First pass on the header row only to discover columns ──────────────
    header_df = pd.read_csv(path, nrows=0, low_memory=False)
    cols = list(header_df.columns)

    label_col = None
    for candidate in ["label", "Label", "detailed-label", "class"]:
        if candidate in cols:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError("No label column found in IoT-23 data")

    # ── Identify numeric feature columns from header ───────────────────────
    skip_meta = {"uid", "proto", "service", "conn_state", "ts",
                 "id.orig_h", "id.resp_h", "history",
                 "local_orig", "local_resp", "unnamed: 0", ""}
    # Use the first chunk to detect dtypes; coerce to numeric to test convertibility
    sample_df = pd.read_csv(path, nrows=5000, low_memory=False)
    numeric_cols = []
    for col in cols:
        if col == label_col or col.lower().strip() in skip_meta:
            continue
        coerced = pd.to_numeric(sample_df[col], errors="coerce")
        # Keep column only if at least 50% of values are numeric
        if coerced.notna().mean() >= 0.5:
            numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError("No numeric columns found in IoT-23 data")

    # Deduplicate, cap at 12
    unique_cols = list(dict.fromkeys(numeric_cols))[:12]

    # ── Print unique label values so we can verify detection ──────────────
    print("[IoT-23] Scanning label values in sample (first 200k rows)…")
    label_sample = pd.read_csv(path, nrows=200_000, usecols=[label_col],
                                low_memory=False)[label_col]
    unique_labels = label_sample.value_counts()
    print("[IoT-23] Label value counts (sample):")
    for lbl, cnt in unique_labels.items():
        print(f"         {cnt:>8,}  '{lbl}'")

    # ── Chunk-read to collect balanced classes ─────────────────────────────
    benign_feats = []   # list of 1-D numpy arrays (12 features each)
    attack_feats = []

    print(f"[IoT-23] Chunk-reading to collect up to {MAX_EACH} rows per class…")

    for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False,
                              usecols=unique_cols + [label_col]):
        labels_raw = chunk[label_col].astype(str).str.strip()
        labels_low = labels_raw.str.lower()

        # Benign: exact match on known benign keywords OR substring 'benign'
        benign_mask = (
            labels_low.isin(["benign", "normal", "background", "-"]) |
            labels_low.str.contains("benign", na=False)
        )

        # Coerce any non-numeric strings (e.g. '-') to NaN, then fill with 0
        raw_df = chunk[unique_cols].copy()
        for c in unique_cols:
            raw_df[c] = pd.to_numeric(raw_df[c], errors="coerce")
        raw = raw_df.fillna(0).values.astype(np.float32)
        # Pad to 12 if needed
        while raw.shape[1] < 12:
            raw = np.hstack([raw, raw[:, -1:]])
        raw = raw[:, :12]

        if len(benign_feats) < MAX_EACH:
            b_raw = raw[benign_mask.values]
            need = MAX_EACH - len(benign_feats)
            benign_feats.extend(b_raw[:need])

        if len(attack_feats) < MAX_EACH:
            a_raw = raw[~benign_mask.values]
            need = MAX_EACH - len(attack_feats)
            attack_feats.extend(a_raw[:need])

        if len(benign_feats) >= MAX_EACH and len(attack_feats) >= MAX_EACH:
            break

    if len(benign_feats) < MIN_BENIGN_NEEDED:
        raise ValueError(
            f"Only found {len(benign_feats)} benign rows after scanning — "
            "check label values printed above."
        )

    feat_all = np.vstack(benign_feats + attack_feats).astype(np.float32)

    # ── Normalise by column max across the combined set ───────────────────
    for i in range(feat_all.shape[1]):
        col_max = np.abs(feat_all[:, i]).max()
        if col_max > 0:
            feat_all[:, i] /= col_max

    nb = len(benign_feats)
    na = len(attack_feats)
    ben = feat_all[:nb]
    atk = feat_all[nb:]

    print(f"[IoT-23] Loaded {na} attack rows, {nb} benign rows")
    return atk, ben


def load_flood(path):
    """Load Kerala flood CSV. Returns (flood_rows, safe_rows) as numpy arrays (3 features each)."""
    df = pd.read_csv(path, low_memory=False)

    # Find label column
    label_col = None
    for candidate in ["FLOODS", "Floods", "flood", "FLOOD"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError("No flood label column found")

    # Find numeric columns excluding metadata and label
    skip_cols = {"YEAR", "SUBDIVISION", "STATE", label_col,
                 "year", "subdivision", "state"}
    numeric_cols = []
    for col in df.columns:
        if col in skip_cols or col.lower() in {s.lower() for s in skip_cols}:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)

    if len(numeric_cols) == 0:
        raise ValueError("No numeric feature columns found in flood data")

    feat_df = df[numeric_cols].copy().fillna(0)
    global_max = feat_df.values.max()
    if global_max == 0:
        global_max = 1.0
    n_cols = len(numeric_cols)

    # Derive 3 features per row
    rows_arr = feat_df.values.astype(np.float32)
    water_level = rows_arr.max(axis=1) / global_max
    rate_of_rise = np.abs(rows_arr.max(axis=1) - rows_arr.min(axis=1)) / global_max
    rainfall_acc = rows_arr.sum(axis=1) / (global_max * n_cols)

    features = np.stack([water_level, rate_of_rise, rainfall_acc], axis=1)

    # Label parsing
    raw_labels = df[label_col].astype(str).str.strip().str.upper()
    flood_mask = raw_labels.isin(["YES", "1", "TRUE"])

    fl = features[flood_mask]
    safe = features[~flood_mask]
    print(f"[Flood] Loaded {len(fl)} flood rows, {len(safe)} safe rows")
    return fl, safe


def try_load_data():
    global attack_rows, benign_rows, flood_rows, safe_rows, data_mode

    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Try both naming conventions (with and without double extension)
    iot_candidates = [
        os.path.join(base_dir, "iot23_data.csv"),
        os.path.join(base_dir, "iot23_data.csv.csv"),
    ]
    flood_candidates = [
        os.path.join(base_dir, "flood_data.csv"),
        os.path.join(base_dir, "flood_data.csv.csv"),
    ]

    iot_ok = False
    for p in iot_candidates:
        if os.path.exists(p):
            try:
                attack_rows, benign_rows = load_iot23(p)
                iot_ok = True
                break
            except Exception as e:
                print(f"[IoT-23] Failed to load {p}: {e}")

    flood_ok = False
    for p in flood_candidates:
        if os.path.exists(p):
            try:
                flood_rows, safe_rows = load_flood(p)
                flood_ok = True
                break
            except Exception as e:
                print(f"[Flood] Failed to load {p}: {e}")

    if iot_ok and flood_ok:
        data_mode = "REAL"
    elif iot_ok or flood_ok:
        data_mode = "SEMI-REAL"
    else:
        data_mode = "SYNTHETIC"

    print(f"DATA MODE: {data_mode}")


# ─────────────────────────────────────────
# PART 2 — TRAINING DATA GENERATORS
# ─────────────────────────────────────────

def generate_cyber_training():
    if attack_rows is not None and benign_rows is not None:
        X = np.vstack([attack_rows, benign_rows])
        y = np.array([1] * len(attack_rows) + [0] * len(benign_rows))
        return X, y

    rng = np.random.default_rng(42)
    n = 3000
    half = n // 2
    X_ben = rng.normal(0.3, 0.07, (half, 12)).clip(0, 1)
    X_atk = rng.normal(0.95, 0.03, (half, 12)).clip(0, 1)
    X = np.vstack([X_ben, X_atk])
    y = np.array([0] * half + [1] * half)
    return X, y


def generate_flood_training():
    if flood_rows is not None and safe_rows is not None:
        X = np.vstack([flood_rows, safe_rows])
        y = np.array([1] * len(flood_rows) + [0] * len(safe_rows))
        return X, y

    rng = np.random.default_rng(42)
    n = 2000
    half = n // 2
    X_safe = rng.normal(0.25, 0.05, (half, 3)).clip(0, 1)
    X_flood = rng.normal(0.88, 0.05, (half, 3)).clip(0, 1)
    X = np.vstack([X_safe, X_flood])
    y = np.array([0] * half + [1] * half)
    return X, y


# ─────────────────────────────────────────
# PART 3 — TRAIN MODELS
# ─────────────────────────────────────────

def _print_model_report(name, model, X_tr, y_tr, X_te, y_te):
    """Print full diagnostics for a trained model. Returns test accuracy."""
    tr_pred = model.predict(X_tr)
    te_pred = model.predict(X_te)

    tr_acc = accuracy_score(y_tr, tr_pred)
    te_acc = accuracy_score(y_te, te_pred)
    prec   = precision_score(y_te, te_pred, zero_division=0)
    rec    = recall_score(y_te, te_pred, zero_division=0)
    f1     = f1_score(y_te, te_pred, zero_division=0)
    n_nodes = model.tree_.node_count
    depth   = model.get_depth()

    print(f"[{name}] ─────────────────────────────")
    print(f"[{name}]  Train accuracy : {tr_acc:.4f}")
    print(f"[{name}]  Test  accuracy : {te_acc:.4f}")
    print(f"[{name}]  Tree nodes     : {n_nodes}")
    print(f"[{name}]  Tree depth     : {depth}")
    print(f"[{name}]  Precision      : {prec:.4f}")
    print(f"[{name}]  Recall         : {rec:.4f}")
    print(f"[{name}]  F1 score       : {f1:.4f}")
    return round(te_acc, 4)


def train_models():
    global cyber_model, flood_model, cyber_acc, flood_acc

    # ── Cyber model ───────────────────────────────────────────────────────
    X_c, y_c = generate_cyber_training()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_c, y_c, test_size=0.3, random_state=42, stratify=y_c
    )
    cyber_model = DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        ccp_alpha=0.001,
    )
    cyber_model.fit(X_tr, y_tr)
    cyber_acc = _print_model_report("Cyber Model", cyber_model, X_tr, y_tr, X_te, y_te)

    # ── Flood model ───────────────────────────────────────────────────────
    X_f, y_f = generate_flood_training()
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
        X_f, y_f, test_size=0.3, random_state=42, stratify=y_f
    )
    flood_model = DecisionTreeClassifier(
        max_depth=6,
        min_samples_split=8,
        min_samples_leaf=4,
        random_state=42,
        ccp_alpha=0.001,
    )
    flood_model.fit(X_tr2, y_tr2)
    flood_acc = _print_model_report("Flood Model", flood_model, X_tr2, y_tr2, X_te2, y_te2)


# ─────────────────────────────────────────
# PART 4 — CITS FORMULA ENGINE
# ─────────────────────────────────────────

def compute_cits(attack_features, flood_features):
    af = np.array(attack_features, dtype=np.float32).reshape(1, -1)
    ff = np.array(flood_features, dtype=np.float32).reshape(1, -1)

    # Step 1 — Cyber inference
    cyber_probs = cyber_model.predict_proba(af)[0]
    classes = list(cyber_model.classes_)
    if 1 in classes:
        idx1 = classes.index(1)
    else:
        idx1 = 1
    attack_score = float(cyber_probs[idx1])
    attack_confidence = float(np.max(cyber_probs))

    # Step 2 — Flood inference
    flood_probs = flood_model.predict_proba(ff)[0]
    fclasses = list(flood_model.classes_)
    if 1 in fclasses:
        fidx1 = fclasses.index(1)
    else:
        fidx1 = 1
    flood_score = float(flood_probs[fidx1])

    # Step 3 — Flood uncertainty
    flood_uncertainty = float(np.clip(1.0 - abs(flood_score - 0.5) * 2.0, 0.0, 1.0))

    # Step 4 — Persistence engine
    high_flag = 1 if (attack_score >= 0.7 or flood_score >= 0.7) else 0
    persistence_buffer.append(high_flag)
    persistence_factor = float(sum(persistence_buffer) / 6)

    # Step 5 — Adjusted components
    adj_attack = float(attack_score * attack_confidence)
    adj_flood = float(flood_score * (1.0 - flood_uncertainty))

    # Step 6 — CITS fusion
    cits = float(np.clip(
        0.45 * adj_attack + 0.45 * adj_flood + 0.10 * persistence_factor,
        0.0, 1.0
    ))

    # Step 7 — CTL classification
    if cits >= 0.85:
        ctl, ctl_label, ctl_color = 4, "EMERGENCY", "#E24B4A"
    elif attack_score >= 0.85 and flood_score >= 0.6:
        ctl, ctl_label, ctl_color = 3, "CROSS THREAT", "#EF9F27"
    elif attack_score >= 0.85:
        ctl, ctl_label, ctl_color = 2, "CYBER THREAT", "#F0997B"
    elif flood_score >= 0.8:
        ctl, ctl_label, ctl_color = 1, "FLOOD THREAT", "#378ADD"
    else:
        ctl, ctl_label, ctl_color = 0, "NORMAL", "#639922"

    return {
        "attack_score": round(attack_score, 4),
        "attack_confidence": round(attack_confidence, 4),
        "flood_score": round(flood_score, 4),
        "flood_uncertainty": round(flood_uncertainty, 4),
        "adj_attack": round(adj_attack, 4),
        "adj_flood": round(adj_flood, 4),
        "persistence_factor": round(persistence_factor, 4),
        "high_flag": high_flag,
        "cits": round(cits, 4),
        "ctl": ctl,
        "ctl_label": ctl_label,
        "ctl_color": ctl_color,
    }


# ─────────────────────────────────────────
# PART 5 — SCENARIO INPUT GENERATORS
# ─────────────────────────────────────────

def _benign_cyber():
    rng = np.random.default_rng()
    if benign_rows is not None and len(benign_rows) > 0:
        return benign_rows[rng.integers(0, len(benign_rows))].tolist()
    return rng.normal(0.3, 0.02, 12).clip(0, 1).tolist()


def _attack_cyber():
    rng = np.random.default_rng()
    if attack_rows is not None and len(attack_rows) > 0:
        return attack_rows[rng.integers(0, len(attack_rows))].tolist()
    return rng.normal(0.95, 0.02, 12).clip(0, 1).tolist()


def _safe_flood():
    rng = np.random.default_rng()
    if safe_rows is not None and len(safe_rows) > 0:
        return safe_rows[rng.integers(0, len(safe_rows))].tolist()
    return rng.normal(0.25, 0.02, 3).clip(0, 1).tolist()


def _flood_flood():
    rng = np.random.default_rng()
    if flood_rows is not None and len(flood_rows) > 0:
        return flood_rows[rng.integers(0, len(flood_rows))].tolist()
    return rng.normal(0.88, 0.02, 3).clip(0, 1).tolist()


def get_inputs(scenario):
    rng = np.random.default_rng()
    if scenario == "normal":
        af = _benign_cyber()
        ff = _safe_flood()
    elif scenario == "cyber_attack":
        af = _attack_cyber()
        ff = _safe_flood()
    elif scenario == "flood":
        af = _benign_cyber()
        ff = _flood_flood()
    elif scenario == "cross_threat":
        af = _attack_cyber()
        ff = _flood_flood()
    elif scenario == "noise":
        af = rng.normal(0.35, 0.01, 12).clip(0, 1).tolist()
        ff = rng.normal(0.30, 0.01, 3).clip(0, 1).tolist()
    else:
        af = _benign_cyber()
        ff = _safe_flood()

    af = [float(np.clip(v, 0, 1)) for v in af]
    ff = [float(np.clip(v, 0, 1)) for v in ff]
    return af, ff


# ─────────────────────────────────────────
# PART 6 — FLASK ROUTES
# ─────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html",
                           data_mode=data_mode,
                           cyber_acc=cyber_acc,
                           flood_acc=flood_acc)


@app.route("/run_window", methods=["POST"])
def run_window():
    global window_counter
    body = request.get_json(silent=True) or {}
    scenario = body.get("scenario", "normal")

    af, ff = get_inputs(scenario)
    result = compute_cits(af, ff)
    window_counter += 1
    result["scenario"] = scenario
    result["window"] = window_counter
    window_history.append(result)

    return jsonify(result)


@app.route("/reset", methods=["POST"])
def reset():
    global window_counter
    persistence_buffer.clear()
    persistence_buffer.extend([0] * 6)
    window_history.clear()
    window_counter = 0
    return jsonify({"status": "ok"})


@app.route("/history")
def history():
    return jsonify(window_history[-30:])


@app.route("/info")
def info():
    real_rows = 0
    if attack_rows is not None:
        real_rows += len(attack_rows)
    if benign_rows is not None:
        real_rows += len(benign_rows)
    if flood_rows is not None:
        real_rows += len(flood_rows)
    if safe_rows is not None:
        real_rows += len(safe_rows)

    return jsonify({
        "data_mode": data_mode,
        "real_rows": real_rows,
        "cyber_acc": cyber_acc,
        "flood_acc": flood_acc,
    })


# ─────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────

try_load_data()
train_models()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
