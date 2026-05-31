import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "fake_real_note_mobilenetv3_best.keras"
IMG_SIZE = 224
CLASS_NAMES = ["fake", "real"]

model = tf.keras.models.load_model(MODEL_PATH)


def predict_image_pil(image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    img_array = tf.keras.utils.img_to_array(image)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0]

    fake_prob = float(prediction[0])
    real_prob = float(prediction[1])

    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    return predicted_class, confidence, fake_prob, real_prob


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict-image", methods=["POST"])
def predict_image():
    file = request.files.get("image")

    if file is None:
        return jsonify({"error": "No image uploaded"})

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    image = Image.open(filepath)
    predicted_class, confidence, fake_prob, real_prob = predict_image_pil(image)

    return jsonify({
        "prediction": predicted_class,
        "confidence": round(confidence * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "real_probability": round(real_prob * 100, 2),
        "image_url": "/" + filepath
    })


@app.route("/predict-webcam", methods=["POST"])
def predict_webcam():
    file = request.files.get("webcam_image")

    if file is None:
        return jsonify({"error": "No webcam image received"})

    image = Image.open(file.stream)
    predicted_class, confidence, fake_prob, real_prob = predict_image_pil(image)

    return jsonify({
        "prediction": predicted_class,
        "confidence": round(confidence * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "real_probability": round(real_prob * 100, 2)
    })


@app.route("/predict-video", methods=["POST"])
def predict_video():
    file = request.files.get("video")

    if file is None:
        return jsonify({"error": "No video uploaded"})

    filename = secure_filename(file.filename)
    video_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(video_path)

    cap = cv2.VideoCapture(video_path)

    fake_scores = []
    real_scores = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % 10 != 0:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        _, _, fake_prob, real_prob = predict_image_pil(image)

        fake_scores.append(fake_prob)
        real_scores.append(real_prob)

    cap.release()

    if len(fake_scores) == 0:
        return jsonify({"error": "No valid frames found in video"})

    avg_fake = float(np.mean(fake_scores))
    avg_real = float(np.mean(real_scores))

    if avg_fake > avg_real:
        prediction = "fake"
        confidence = avg_fake
    else:
        prediction = "real"
        confidence = avg_real

    return jsonify({
        "prediction": prediction,
        "confidence": round(confidence * 100, 2),
        "fake_probability": round(avg_fake * 100, 2),
        "real_probability": round(avg_real * 100, 2),
        "frames_checked": len(fake_scores)
    })


if __name__ == "__main__":
    app.run(debug=True)