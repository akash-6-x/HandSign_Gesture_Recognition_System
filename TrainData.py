import os

import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import os
print(os.getcwd())
# Load data
while(True):
    trainWhichModel = int(input("1-->Numerical Model with Numerical Data\n2-->Alphabets Model with Alphabets Data\nYour Input: "))
    if(trainWhichModel == 1 or trainWhichModel == 2):
        break
    else:
        print("Provide a valid input")
data = pd.read_csv("Data/NumbersDataset.csv", header=None) if(trainWhichModel == 1) else pd.read_csv("Data/AlphabetsDataset.csv", header=None)

# Split X and y
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Convert labels to categorical
y = to_categorical(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Build model
model = Sequential()
model.add(Dense(256, activation='relu', input_shape=(X.shape[1],)))
model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
# model.add(Dense(128, activation='relu', input_shape=(X.shape[1],)))
# model.add(Dense(64, activation='relu'))
model.add(Dense(y.shape[1], activation='softmax'))

# Compile
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=20)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)

# Save model
model.save("Models/gesture_numbers.h5") if(trainWhichModel == 1) else model.save("Models/gesture_alphabets.h5")