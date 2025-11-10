import cv2
from ai_face_persona.face_detector import FaceMeshDetector
from ai_face_persona.overlay_utils import draw_landmarks
from ai_face_persona.emotion_model import estimate_emotion_from_landmarks

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    detector = FaceMeshDetector(static_mode=False, max_faces=1, refine=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = detector.find_face_mesh(frame)
        out = draw_landmarks(frame, results)

        # Estimate emotion and display it
        emotion = estimate_emotion_from_landmarks(results)
        cv2.putText(out, f"Emotion: {emotion}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        cv2.imshow("AI Face Persona - Emotion Overlay", out)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
