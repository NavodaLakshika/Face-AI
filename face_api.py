from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
import tempfile

app = FastAPI()

labels = {0: "ronaldo"}
THRESHOLD = 60

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

model = cv2.face.LBPHFaceRecognizer_create()
model.read("face_model.yml")

@app.post("/verify-face")
async def verify_face(file: UploadFile = File(...)):
    contents = await file.read()

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(contents)
        image_path = tmp.name

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return {"success": False, "message": "No face detected"}

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        label, confidence = model.predict(face)

        if confidence < THRESHOLD:
            return {
                "success": True,
                "user": labels.get(label),
                "confidence": float(confidence)
            }

    return {"success": False, "message": "Unknown face"}
