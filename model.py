import os
import cv2
import numpy as np
import pickle
import urllib.request
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = "model.pkl"

# mediapipe face detector model file (downloaded once)
_MP_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blaze_face_short_range.tflite")
_MP_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

def _ensure_mp_model():
    if not os.path.exists(_MP_MODEL_PATH):
        print("Downloading mediapipe face detection model...")
        urllib.request.urlretrieve(_MP_MODEL_URL, _MP_MODEL_PATH)

def _make_detector():
    import mediapipe as mp
    _ensure_mp_model()
    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=_MP_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        min_detection_confidence=0.5
    )
    return FaceDetector.create_from_options(options)

# ---- Utility: extract face crop -> small grayscale vector (embedding) ----
def crop_face_and_embed(bgr_image, detection):
    h, w = bgr_image.shape[:2]
    bbox = detection.bounding_box
    x1 = int(max(0, bbox.origin_x))
    y1 = int(max(0, bbox.origin_y))
    x2 = int(min(w, bbox.origin_x + bbox.width))
    y2 = int(min(h, bbox.origin_y + bbox.height))
    if x2 <= x1 or y2 <= y1:
        return None
    face = bgr_image[y1:y2, x1:x2]
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, (32, 32), interpolation=cv2.INTER_AREA)
    emb = face.flatten().astype(np.float32) / 255.0
    return emb

def extract_embedding_for_image(stream_or_bytes):
    import mediapipe as mp
    data = stream_or_bytes.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with _make_detector() as detector:
        result = detector.detect(mp_image)
    if not result.detections:
        return None
    return crop_face_and_embed(img, result.detections[0])

# ---- Load model helpers ----
def load_model_if_exists():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict_with_model(clf, emb):
    proba = clf.predict_proba([emb])[0]
    idx = np.argmax(proba)
    label = clf.classes_[idx]
    conf = float(proba[idx])
    return label, conf

# ---- Training function used in background ----
def train_model_background(dataset_dir, progress_callback=None):
    import mediapipe as mp

    X = []
    y = []
    student_dirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    total_students = max(1, len(student_dirs))
    processed = 0

    with _make_detector() as detector:
        for sid in student_dirs:
            folder = os.path.join(dataset_dir, sid)
            files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            for fn in files:
                path = os.path.join(folder, fn)
                img = cv2.imread(path)
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(mp_image)
                if not result.detections:
                    continue
                emb = crop_face_and_embed(img, result.detections[0])
                if emb is None:
                    continue
                X.append(emb)
                y.append(int(sid))
            processed += 1
            if progress_callback:
                pct = int((processed / total_students) * 80)
                progress_callback(pct, f"Processed {processed}/{total_students} students")

    if len(X) == 0:
        if progress_callback:
            progress_callback(0, "No training data found")
        return

    X = np.stack(X)
    y = np.array(y)

    if progress_callback:
        progress_callback(85, "Training RandomForest...")
    clf = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)
    clf.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)

    if progress_callback:
        progress_callback(100, "Training complete")
