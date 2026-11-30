python -m pip install numpy pandas matplotlib scikit-learn tensorflow

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
X = np.random.rand(100,10,1)
y = np.random.rand(100,1)
model = Sequential([LSTM(10, input_shape=(10,1)), Dense(1)])
model.compile(optimizer='adam', loss='mse')
model.fit(X,y,epochs=1,verbose=0); print(model.predict(X[:1]).shape)