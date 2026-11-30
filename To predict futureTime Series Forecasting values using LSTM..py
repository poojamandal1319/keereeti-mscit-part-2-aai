python -m pip install numpy pandas matplotlib scikit-learn tensorflow
python -m pip install numpy tensorflow matplotlib


import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

X = np.random.rand(100,10,1)
y = np.random.rand(100,1)

model = Sequential([LSTM(10), Dense(1)])
model.compile(optimizer='adam', loss='mse')
model.fit(X,y,epochs=1,verbose=0)

p = model.predict(X[:10],verbose=0)
plt.plot(y[:10], label='Actual')
plt.plot(p, label='Predicted')
plt.legend()
plt.show()
