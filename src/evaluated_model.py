from joblib import load
model = load("../models/best_rf_model.pkl")

importances_of_features = model.feature_importances_
#print(importances_of_features)

feature_names = [
    "X_Minimum",
    "X_Maximum",
    "Y_Minimum",
    "Y_Maximum",
    "Pixels_Areas",
    "X_Perimeter",
    "Y_Perimeter",
    "Sum_of_Luminosity",
    "Minimum_of_Luminosity",
    "Maximum_of_Luminosity",
    "Length_of_Conveyer",
    "TypeOfSteel_A300",
    "TypeOfSteel_A400",
    "Steel_Plate_Thickness",
    "Edges_Index",
    "Empty_Index",
    "Square_Index",
    "Outside_X_Index",
    "Edges_X_Index",
    "Edges_Y_Index",
    "Outside_Global_Index",
    "LogOfAreas",
    "Log_X_Index",
    "Log_Y_Index",
    "Orientation_Index",
    "Luminosity_Index",
    "SigmoidOfAreas"
]
#feature name from actual data set obtained from url:https://archive.ics.uci.edu/dataset/198/steel+plates+faults?utm_source=chatgpt.com

import numpy as np
indices = np.argsort(importances_of_features)[::-1]

#for i in indices[:26]:
 #   print(feature_names[i], importances_of_features[i])

for i in indices[:5]:
    print(feature_names[i], importances_of_features[i])