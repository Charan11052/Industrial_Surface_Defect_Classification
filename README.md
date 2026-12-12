## Industrial Surface Defect Classification
<br>
A Machine Learning model that classifies industrial steel plate surface defects into 7 different defect categories using numerical defect features.<br>
<br>

## Features<br>
<br>
->Multiclass classification of 7 different surface defect types<br>
->Class distribution and imbalance analysis<br>
->Comparison of Decision Tree, Random Forest and Support Vector Machine(SVM)<br>
->Feature scaling for SVM using StandardScaler<br>
->Confusion Matrix analysis for identifying model misclassifications<br>
->Random Forest feature importance analysis<br>
->Class imbalance handling using balanced class weights<br>
->Hyperparameter tuning using GridSearchCV with 5-fold cross-validation<br>
->Final model optimized using Macro F1 score<br>
<br>

## Python packages used<br>
<br>
->Pandas<br>
->NumPy<br>
->Scikit-learn<br>
->Joblib<br>
<br>

## Dataset<br>
<br>
UCI Steel Plates Faults Dataset<br>
<br>
->1941 samples<br>
->27 numerical input features<br>
->7 defect classes<br>
<br>
Dataset: https://archive.ics.uci.edu/dataset/198/steel+plates+faults<br>
<br>

## Machine Learning Pipeline<br>
<br>
Steel Plates Faults Dataset<br>
|<br>
Dataset preprocessing and separation of input features and target classes<br>
|<br>
Conversion of one-hot encoded targets into multiclass labels<br>
|<br>
Class distribution analysis<br>
|<br>
75%-25% stratified Train-Test split<br>
|<br>
Decision Tree / Random Forest / Support Vector Machine<br>
|<br>
Model comparison using Accuracy, Macro F1 and Weighted F1<br>
|<br>
Confusion Matrix and Feature Importance analysis<br>
|<br>
Class imbalance analysis using balanced class weights<br>
|<br>
Random Forest Hyperparameter Tuning using GridSearchCV<br>
|<br>
Final Tuned Random Forest Model<br>
<br>

## Model Comparison<br>
<br>
->Decision Tree: Accuracy = 74%, Macro F1 = 0.76<br>
->Random Forest: Accuracy = 78%, Macro F1 = 0.80<br>
->SVM: Accuracy = 75%, Macro F1 = 0.75<br>
->Balanced Random Forest: Accuracy = 77%, Macro F1 = 0.80<br>
->Tuned Random Forest: Accuracy = 77%, Macro F1 = 0.80<br>
<br>

## Hyperparameter Tuning<br>
<br>
->Hyperparameter tuning was performed on the Random Forest using GridSearchCV with 5-fold cross-validation.<br>
->162 hyperparameter configurations were evaluated, resulting in a total of 810 model fits.<br>
->Macro F1 was used as the scoring metric because the dataset contains imbalanced defect classes and balanced performance across all 7 classes was preferred over optimizing only overall accuracy.<br>
<br>

Best Hyperparameters:<br>
<br>
->n_estimators = 300<br>
->max_depth = 20<br>
->min_samples_split = 2<br>
->min_samples_leaf = 1<br>
->class_weight = "balanced"<br>
<br>

->Best Cross-Validation Macro F1 = 0.8066<br>
<br>

## Final Model<br>
<br>
The Tuned Random Forest was selected as the final model.<br>
<br>
Although the baseline Random Forest achieved the highest accuracy of 78%, the tuned model achieved 77% accuracy while significantly improving the recall of less represented defect classes.<br>
<br>
->Class 0 Recall improved from 56% to 87%<br>
->Class 5 Recall improved from 65% to 74%<br>
<br>
This improvement came at the cost of reduced recall for the majority Class 6. The final model was therefore selected based on more balanced multiclass defect recognition rather than overall accuracy alone.<br>
<br>

## Most Important Features<br>
<br>
The top 5 features identified by the final Tuned Random Forest were:<br>
<br>
->Length_of_Conveyer<br>
->Pixels_Areas<br>
->LogOfAreas<br>
->Outside_X_Index<br>
->Sum_of_Luminosity<br>
<br>

The trained final model is saved using Joblib for future evaluation and prediction without retraining the complete GridSearchCV pipeline.<br>