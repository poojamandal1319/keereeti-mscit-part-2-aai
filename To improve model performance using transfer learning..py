python -m pip install tensorflow

from tensorflow.keras.applications import MobileNet
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Model
base = MobileNet(weights='imagenet', include_top=False, pooling='avg')
base.trainable = False
model = Model(base.input, Dense(10, activation='softmax')(base.output))
print(model.output_shape)