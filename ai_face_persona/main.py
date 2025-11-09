import cv2

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Could not open webcam.')
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow('AI Face Persona - Baseline', frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
