import cv2
import numpy as np
import tensorflow_hub as hub

class DeepEmotionModel:
    def __init__(self):
        print("Loading TensorFlow-Hub FER model...")
        self.model = hub.load("https://tfhub.dev/tensorflow/ferplus/1")
        self.class_names = [
            "neutral", "happiness", "surprise", "sadness",
            "anger", "disgust", "fear", "contempt"
        ]
        # Emotion-to-color mapping (BGR)
        self.emotion_colors = {
            "neutral": (255, 255, 255),   # white
            "happiness": (0, 255, 255),   # yellow
            "surprise": (255, 255, 0),    # cyan
            "sadness": (255, 0, 0),       # blue
            "anger": (0, 0, 255),         # red
            "disgust": (0, 128, 0),       # green
            "fear": (128, 0, 128),        # purple
            "contempt": (0, 165, 255)     # orange
        }

    def predict_emotion(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224)) / 255.0
        input_tensor = np.expand_dims(resized, axis=0).astype(np.float32)
        preds = self.model(input_tensor)
        label = self.class_names[int(np.argmax(preds))]
        confidence = float(np.max(preds))
        return label, confidence, self.emotion_colors.get(label, (255, 255, 255))
