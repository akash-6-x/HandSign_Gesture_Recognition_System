import cv2
import mediapipe as mp
import numpy as np
from keras.models import load_model

import os
print(os.getcwd())
print(__file__)
# LOAD BOTH MODELS
model_numbers = load_model("Models/gesture_numbers.h5")
model_alphabets = load_model("Models/gesture_alphabets.h5")

# LABELS
labels_numbers = {
    0:"0",1:"1",2:"2",3:"3",4:"4",
    5:"5",6:"6",7:"7",8:"8",9:"9",10:"10",
    11:"yes",12:"no"
}

labels_alphabets = {
    65:"A",66:"B",67:"C",68:"D",69:"E",70:"F",71:"G",
    72:"H",73:"I",74:"J",75:"K",76:"L",77:"M",
    78:"N",79:"O",80:"P",81:"Q",82:"R",83:"S",
    84:"T",85:"U",86:"V",87:"W",88:"X",89:"Y",90:"Z"
}

# MODE (default)
mode = "number"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# HISTORY FOR STABILITY
history = []

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key = cv2.waitKey(1)

    # SWITCH MODES
    if key == ord('a'):
        mode = "alphabet"
    elif key == ord('n'):
        mode = "number"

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

            data = np.array(data).reshape(1, -1)

            # SELECT MODEL
            if mode == "number":
                prediction = model_numbers.predict(data)
                labels = labels_numbers
            else:
                prediction = model_alphabets.predict(data)
                labels = labels_alphabets

            class_id = np.argmax(prediction)
            confidence = np.max(prediction)

            # CONFIDENCE + STABILITY
            if confidence > 0.7:
                history.append(class_id)
            else:
                history.append(-1)

            if len(history) > 5:
                history.pop(0)

            if history.count(history[0]) == len(history) and history[0] != -1:
                final_label = labels[history[0]]
            else:
                final_label = ""

            cv2.putText(frame, f"Prediction: {final_label}", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

    # SHOW MODE
    cv2.putText(frame, f"Mode: {mode}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Prediction", frame)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()