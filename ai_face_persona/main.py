import cv2
from .face_detector import FaceMeshDetector
from .overlay_utils import draw_landmarks

def main():
    cap = cv2.VideoCapture(0)
    detector = FaceMeshDetector(static_mode=False, max_faces=1, refine=False)
    if not cap.isOpened():
        print('Could not open webcam.')
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector.find_face_mesh(frame)
        out = draw_landmarks(frame, results)
        cv2.imshow('AI Face Persona - Face Landmarks', out)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
