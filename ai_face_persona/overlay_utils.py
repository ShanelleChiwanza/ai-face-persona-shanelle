import cv2

def draw_landmarks(frame, results):
    out = frame.copy()
    if not results or not results.multi_face_landmarks:
        return out
    for face_landmarks in results.multi_face_landmarks:
        h, w, _ = frame.shape
        for lm in face_landmarks.landmark:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(out, (x, y), 1, (0, 255, 0), -1)
    return out
