import math

def estimate_emotion_from_landmarks(results):
    """
    Basic heuristic to detect smiles vs neutral expression.
    Returns: "happy", "neutral", or "surprised"
    """
    if not results or not results.multi_face_landmarks:
        return "neutral"

    face_landmarks = results.multi_face_landmarks[0]
    # pick two mouth landmarks (approx indices)
    top_lip = face_landmarks.landmark[13]
    bottom_lip = face_landmarks.landmark[14]

    mouth_open = abs(bottom_lip.y - top_lip.y)

    if mouth_open > 0.045:
        return "surprised"
    elif mouth_open > 0.020:
        return "happy"
    else:
        return "neutral"
