python -m pip install numpy pandas matplotlib scikit-learn tensorflow
python -m pip install numpy tensorflow matplotlib

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

X = np.random.rand(100,10,1)
y = np.random.rand(100,1)

model = Sequential([
    LSTM(10, input_shape=(10,1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X,y,epochs=1,verbose=0)

pred = model.predict(X[:10], verbose=0)

plt.plot(y[:10], label='Actual')
plt.plot(pred, label='Predicted')
plt.title('LSTM Time Series Forecasting')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.show()
