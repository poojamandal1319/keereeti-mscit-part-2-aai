python -m pip install tensorflow transformers torch pandas numpy scikit-learn ultralytics opencv-python matplotlib scikit-optimize

python -m pip install tensorflow


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
model = Sequential([SimpleRNN(4, input_shape=(3,1)), Dense(1)])
model.compile(optimizer='adam', loss='mse')
print(model.predict(tf.ones((1,3,1))).shape)
