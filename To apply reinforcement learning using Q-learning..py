python -m pip install numpy

import numpy as np
q = np.zeros((3,2))
for i in range(5):
    state, action, reward = 0, 1, 10
    q[state,action] += 0.1*(reward + 0.9*0 - q[state,action])
print(q)
print("Best Action:", np.argmax(q[0]))