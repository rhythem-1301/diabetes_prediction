# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import numpy as np
import pickle

loaded_model = pickle.load(
    open("/Users/rhythemsharmaa/Downloads/trained_model.sav", "rb")
)

input_data = (5, 190, 70, 18, 175, 25.8, 0.587, 67)

input_data_as_numpy = np.asarray(input_data)
reshaped = input_data_as_numpy.reshape(1, -1)

prediction = loaded_model.predict(reshaped)
print(prediction)

if prediction[0] == 0:
    print('The person is not diabetic')
else:
    print('The person is diabetic')