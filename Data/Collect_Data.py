import cv2
import mediapipe as mp
import csv
import pathlib

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands()
cap = cv2.VideoCapture(0)

DATA_DIR = pathlib.Path(__file__).resolve().parent
DATA_FILE = DATA_DIR / "dataNew.csv"

file = open(DATA_FILE, mode='a', newline='')
writer = csv.writer(file)

label = input("Enter label: ")

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key = cv2.waitKey(1)
    
    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            
            data = []

            base_x = hand.landmark[0].x
            base_y = hand.landmark[0].y
            base_z = hand.landmark[0].z

            for lm in hand.landmark:
                data.append(lm.x - base_x)
                data.append(lm.y - base_y)
                data.append(lm.z - base_z)

            # for lm in hand.landmark:
            #     data.append(lm.x)
            #     data.append(lm.y)
                # data.append(lm.z)

            if key == ord('s'):  # press 's' to save
                data.append(label)
                writer.writerow(data)
                print("Saved")

    cv2.imshow("Collecting Data", frame)

    if key == 27:
        break

file.close()
cap.release()
cv2.destroyAllWindows()