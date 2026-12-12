import pandas as pd
import numpy as np

df = pd.read_csv('../data/Faults.NNA', sep=r'\s+',header= None)

"""
print(df.head())
print(df.describe())
print(df.info())
print(df.shape)    
"""


# Checking the type of defect cols 27-33 describe the type of defect via one hot encoding.
#print(df.iloc[:, -10:].head(10)) 

x =df.iloc[:,0:27]
y=df.iloc[:,27:34]

y=np.argmax(y,axis=1)#for decision tree model one hot encoding turns to single value

unique=np.unique(y,return_counts=True)[0]
counts=np.unique(y,return_counts=True)[1]
#print(counts[2:5])

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.75,test_size=0.25,random_state=42,stratify=y)

#Decision tree
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(x_train,y_train)
predictions_of__dt_model = dt_model.predict(x_test)

#Random forest
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(x_train,y_train)
predictions_of_rf_model = rf_model.predict(x_test)

#Support vector machine (SVM)
from sklearn.preprocessing import StandardScaler
scalar = StandardScaler()# sets mean to zero and standard deviation to one i.e x_scaled = (x - mean)/standard deviation

x_train_scaled=scalar.fit_transform(x_train)
x_test_scaled=scalar.transform(x_test)

from sklearn.svm import SVC
svm_model=SVC()# using RBF kernal by default

svm_model.fit(x_train_scaled,y_train)
predictions_of_svm_model=svm_model.predict(x_test_scaled)

#all the above are without any hyperparamter tuning

#confusion matrxi
from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,predictions_of_rf_model) #its best performing before any importnce given to features and with default hyperparamters

#print(cm)
# CM is Actual x predicted matrix i.e, if n = cm[i][j] it means n samples are classfied as class-j but they belong to class-i 

#Checking importance of features 
importances_of_features = rf_model.feature_importances_

#print(importances_of_features)

#sorting the importances 
indices = np.argsort(importances_of_features)[::-1]

#For a balanced random tree i.e more importance for the less frequent defect classes 
rf_balanced_model=RandomForestClassifier(class_weight="balanced",random_state=42)
rf_balanced_model.fit(x_train,y_train)
rf_model_balanced_predictions = rf_balanced_model.predict(x_test)

from sklearn.model_selection import GridSearchCV
parameters_grid = {
    "n_estimators":[100,200,300],
    "max_depth":[None,10,20],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,4],
    "class_weight":[None,"balanced"]      
}
#3*3*3*3*2=162
grid_model = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=parameters_grid,
    cv=5,#5*162
    scoring="f1_macro",
    verbose=3 # Not really neccessary just shows you the progess of the model 
)
#From scoring and balanced weight , we are essentially treating all clases equally rather than improving overall accuracy
"""
baseline RF achieved the highest accuracy (78%), while Macro-F1 tuning produced a model with much stronger minority-class recall (Class 0: 56% → 87%) at a small accuracy cost (78% → 77%)
"""

"""
grid_model.fit(x_train,y_train)
#print(grid_model.best_params_)
#print(grid_model.best_score_)

predictions_of_grid_model=grid_model.predict(x_test)

CM=confusion_matrix(y_test,predictions_of_grid_model)
#print(CM)
"""
from sklearn.metrics import classification_report
#print(classification_report(y_test,predictions_of_grid_model))

from joblib import dump

dump(grid_model.best_estimator_, "../models/best_rf_model.pkl")
