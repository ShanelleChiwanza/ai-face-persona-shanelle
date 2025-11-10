import cv2
import mediapipe as mp
from ai_face_persona.face_detector import FaceMeshDetector
from ai_face_persona.overlay_utils import draw_landmarks
from ai_face_persona.deep_emotion_model import DeepEmotionModel

def main():
    cap = cv2.VideoCapture(0)
    detector = FaceMeshDetector(static_mode=False, max_faces=1, refine=False)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    detector = FaceMeshDetector(static_mode=False, max_faces=1, refine=False)
    emotion_model = DeepEmotionModel()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector.find_face_mesh(frame)
        out = draw_landmarks(frame, results)

        emotion, conf, color = emotion_model.predict_emotion(frame)
        label_text = f"{emotion} ({conf*100:.1f}%)"
        cv2.putText(out, label_text, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        # Add a soft overlay tint matching the emotion color
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (out.shape[1], out.shape[0]), color, -1)
        cv2.addWeighted(overlay, 0.05, out, 0.95, 0, out)

        cv2.imshow("AI Face Persona – Emotion Spectrum", out)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
