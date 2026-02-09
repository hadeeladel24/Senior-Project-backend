# # from flask import Flask, request, jsonify
# # from flask_cors import CORS
# # import numpy as np
# # import tensorflow as tf
# # import joblib
# # import json
# # import os

# # # مسار ملف app.py
# # BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# # # ✅ خلي Model folder محسوب بالنسبة للمشروع بدل hardcode
# # PROJECT_DIR = os.path.dirname(BASE_DIR)

# # MODEL_DIR = os.path.join(PROJECT_DIR, "Model")

# # MODEL_PATH  = os.path.join(MODEL_DIR, "cnn_lstm_model.keras")
# # SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
# # FEAT_PATH   = os.path.join(MODEL_DIR, "feature_cols.json")

# # # ✅ تحقق سريع قبل التحميل (يعطيك سبب واضح بدل crash مبهم)
# # for p in [MODEL_PATH, SCALER_PATH, FEAT_PATH]:
# #     if not os.path.exists(p):
# #         raise FileNotFoundError(f"Missing file: {p}")

# # model  = tf.keras.models.load_model(MODEL_PATH)
# # scaler = joblib.load(SCALER_PATH)

# # with open(FEAT_PATH, "r", encoding="utf-8") as f:
# #     feature_cols = json.load(f)

# # TIME_STEPS = 10
# # N_FEATURES = len(feature_cols)  # لازم 502

# # app = Flask(__name__)
# # CORS(app)

# # def preprocess(window_10x502):
# #     x = np.asarray(window_10x502, dtype=np.float32)
# #     if x.shape != (TIME_STEPS, N_FEATURES):
# #         raise ValueError(f"Bad shape {x.shape}, expected {(TIME_STEPS, N_FEATURES)}")

# #     x = scaler.transform(x).astype(np.float32)   # (10,502)
# #     x = x[None, ...]                             # (1,10,502)
# #     return x

# # @app.get("/health")
# # def health():
# #     return jsonify({
# #         "ok": True,
# #         # "base_dir": BASE_DIR,
# #         # "model_dir": MODEL_DIR,
# #         # "model_path": MODEL_PATH,
# #         "time_steps": TIME_STEPS,
# #         "n_features": N_FEATURES
# #     })


# # # ... افترض عندك model و scaler محمّلين ومعرّفين
# # # model: keras model
# # # scaler: StandardScaler
# # # timeSteps=10, nFeatures=502

# # @app.post("/predict_batch")
# # def predict_batch():
# #     data = request.get_json(force=True)
# #     windows = data.get("windows", None)
# #     if windows is None:
# #         return jsonify({"error": "Missing 'windows'"}), 400

# #     X = np.asarray(windows, dtype=np.float32)  # (B,10,502)
# #     if X.ndim != 3 or X.shape[1] != 10:
# #         return jsonify({"error": f"Bad shape {X.shape}, expected (B,10,502)"}), 400

# #     B, T, F = X.shape

# #     # نفس preprocessing اللي ضمنتيه قبل: scaler على آخر بعد
# #     X2 = X.reshape(-1, F)                  # (B*10,502)
# #     X2 = scaler.transform(X2).astype(np.float32)
# #     Xn = X2.reshape(B, T, F)               # (B,10,502)

# #     # inference batch
# #     probs = model.predict(Xn, verbose=0).reshape(-1).astype(float).tolist()

# #     return jsonify({"probs": probs, "batch": B})


# # if __name__ == "__main__":
# #     # مهم: debug=True أحياناً يعمل تحميل مرتين
# #     app.run(host="0.0.0.0", port=5000, debug=True)


# # app.py
# import os
# import json
# import numpy as np
# import joblib
# import tensorflow as tf
# import keras
# from flask import Flask, request, jsonify

# app = Flask(__name__)

# # ======================
# # CONFIG
# # ======================
# MODEL_PATH  = r"Model\cnn_lstm_model.keras"     # عدّليه
# SCALER_PATH = r"Model\scaler.pkl"              # عدّليه
# FEAT_PATH   = r"Model\feature_cols.json"       # عدّليه

# # ======================
# # Load assets once
# # ======================
# if not os.path.exists(MODEL_PATH):
#     raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
# if not os.path.exists(SCALER_PATH):
#     raise FileNotFoundError(f"Missing scaler: {SCALER_PATH}")
# if not os.path.exists(FEAT_PATH):
#     raise FileNotFoundError(f"Missing feature_cols: {FEAT_PATH}")

# model = keras.models.load_model(MODEL_PATH)
# scaler = joblib.load(SCALER_PATH)

# with open(FEAT_PATH, "r", encoding="utf-8") as f:
#     feature_cols = json.load(f)

# N_FEATURES = len(feature_cols)
# TIME_STEPS = 10

# def _validate_window(window):
#     """
#     expects window as list (10, 502)
#     """
#     x = np.array(window, dtype=np.float32)

#     if x.ndim != 2:
#         raise ValueError(f"window must be 2D (time, features). got shape {x.shape}")

#     if x.shape[0] != TIME_STEPS:
#         raise ValueError(f"Expected time_steps={TIME_STEPS}, got {x.shape[0]}")

#     if x.shape[1] != N_FEATURES:
#         raise ValueError(f"Expected n_features={N_FEATURES}, got {x.shape[1]}")

#     return x  # (10,502)

# def _predict_from_scaled_window(x_10xF):
#     """
#     x_10xF is already scaled
#     """
#     x = x_10xF[None, ...].astype(np.float32)  # (1,10,F)
#     prob = float(model.predict(x, verbose=0)[0][0])
#     return prob

# def _predict_from_raw_window(x_10xF):
#     """
#     raw -> apply scaler -> predict
#     """
#     # scaler expects 2D (n_samples, n_features)
#     x_scaled = scaler.transform(x_10xF.astype(np.float32)).astype(np.float32)  # (10,F)
#     return _predict_from_scaled_window(x_scaled)

# @app.get("/health")
# def health():
#     return jsonify({"ok": True, "features": N_FEATURES, "time_steps": TIME_STEPS})

# @app.post("/predict_raw")
# def predict_raw():
#     """
#     body:
#     {
#       "window": [[...502...]*10],
#       "thr": 0.25   (اختياري)
#     }
#     """
#     data = request.get_json(force=True, silent=False) or {}
#     if "window" not in data:
#         return jsonify({"error": "Missing 'window' field"}), 400

#     try:
#         x = _validate_window(data["window"])     # (10,F) raw
#         prob = _predict_from_raw_window(x)       # scaling inside
#         thr = float(data.get("thr", 0.5))
#         pred = int(prob >= thr)
#         return jsonify({"prob": prob, "pred": pred, "thr": thr})
#     except Exception as e:
#         return jsonify({"error": str(e)}), 400

# @app.post("/predict_scaled")
# def predict_scaled():
#     """
#     body:
#     {
#       "window": [[...502...]*10],  <-- ALREADY SCALED
#       "thr": 0.25   (اختياري)
#     }
#     """
#     data = request.get_json(force=True, silent=False) or {}
#     if "window" not in data:
#         return jsonify({"error": "Missing 'window' field"}), 400

#     try:
#         x = _validate_window(data["window"])     # (10,F) scaled already
#         prob = _predict_from_scaled_window(x)    # NO scaler here ✅
#         thr = float(data.get("thr", 0.5))
#         pred = int(prob >= thr)
#         return jsonify({"prob": prob, "pred": pred, "thr": thr})
#     except Exception as e:
#         return jsonify({"error": str(e)}), 400

# if __name__ == "__main__":
#     # شغّلي: python app.py
#     app.run(host="0.0.0.0", port=5000, debug=True)



from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import joblib
import json
import os
 
# مسار ملف app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model folder: EpiCare_Backend_ML/Model
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, "Model")

MODEL_PATH  = os.path.join(MODEL_DIR, "cnn_lstm_model.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEAT_PATH   = os.path.join(MODEL_DIR, "feature_cols.json")

# تحقق من الملفات
for p in [MODEL_PATH, SCALER_PATH, FEAT_PATH]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing file: {p}")

model  = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(FEAT_PATH, "r", encoding="utf-8") as f:
    feature_cols = json.load(f)

TIME_STEPS = 10
N_FEATURES = len(feature_cols)  # لازم يطابق model.input_shape[2] (مثلاً 502)

# (اختياري لكن مهم للتأكد)
# إذا حابة تمنعي mismatch:
expected_T = model.input_shape[1]
expected_F = model.input_shape[2]
if expected_T is not None and expected_T != TIME_STEPS:
    raise ValueError(f"TIME_STEPS={TIME_STEPS} but model expects {expected_T}")
if expected_F is not None and expected_F != N_FEATURES:
    raise ValueError(f"N_FEATURES={N_FEATURES} but model expects {expected_F}")

app = Flask(__name__)
CORS(app)

@app.get("/health")
def health():
    return jsonify({
        "ok": True,
        "time_steps": TIME_STEPS,
        "n_features": N_FEATURES
    })

def _validate_batch(X, expect_scaled: bool):
    """
    X: numpy array expected shape (B, TIME_STEPS, N_FEATURES)
    expect_scaled: فقط للرسائل/التوضيح
    """
    if not isinstance(X, np.ndarray):
        raise ValueError("Input is not a numpy array")

    if X.ndim != 3:
        raise ValueError(f"Bad ndim {X.ndim}, expected 3")

    B, T, F = X.shape
    if T != TIME_STEPS or F != N_FEATURES:
        raise ValueError(f"Bad shape {X.shape}, expected (B,{TIME_STEPS},{N_FEATURES})")

    if not np.isfinite(X).all():
        raise ValueError("Input contains NaN or Inf")

    return B

@app.post("/predict_batch")
def predict_batch():
    """
    يستقبل windows RAW (غير scaled) على شكل:
    {
      "windows": [[[...502...]*10]*B],
      "thr": 0.25,           (اختياري)
      "return_preds": true   (اختياري)
    }
    """
    data = request.get_json(force=True) or {}
    windows = data.get("windows")
    thr = float(data.get("thr", 0.6))
    return_preds = bool(data.get("return_preds", True))

    if windows is None:
        return jsonify({"error": "Missing 'windows'"}), 400

    try:
        X = np.asarray(windows, dtype=np.float32)  # (B,10,502)
        B = _validate_batch(X, expect_scaled=False)


        # scaling على آخر بعد
        X2 = X.reshape(-1, N_FEATURES)                  # (B*10,502)
        X2 = scaler.transform(X2).astype(np.float32)
        Xn = X2.reshape(B, TIME_STEPS, N_FEATURES)      # (B,10,502)

        probs = model.predict(Xn, verbose=0).reshape(-1).astype(float)

        resp = {"probs": probs.tolist(), "batch": int(B)}
        if return_preds:
            preds = (probs >= thr).astype(int).tolist()
            resp.update({"preds": preds, "thr": thr})

        return jsonify(resp)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.post("/predict_batch_scaled")
def predict_batch_scaled():
    """
    ✅ يستقبل windows ALREADY-SCALED (لا يعمل scaler.transform)
    الشكل:
    {
      "windows_scaled": [[[...502...]*10]*B],
      "thr": 0.25,           (اختياري)
      "return_preds": true   (اختياري)
    }
    """
    data = request.get_json(force=True) or {}
    windows = data.get("windows")
    thr = float(data.get("thr", 0.25))
    return_preds = bool(data.get("return_preds", True))

    if windows is None:
        return jsonify({"error": "Missing 'windows_scaled'"}), 400

    try:
        Xs = np.asarray(windows, dtype=np.float32)  # (B,10,502) scaled
        B = _validate_batch(Xs, expect_scaled=True)

        probs = model.predict(Xs, verbose=0).reshape(-1).astype(float)

        resp = {"probs": probs.tolist(), "batch": int(B), "scaled": True}
        if return_preds:
            preds = (probs >= thr).astype(int).tolist()
            resp.update({"preds": preds, "thr": thr})

        return jsonify(resp)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
