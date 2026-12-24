
import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not detected!")
else:
    print("Webcam is working!")

    while True:
        success, frame = cap.read()

        if not success:
            print("Failed to capture video")
            break

        cv2.imshow("Webcam Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
