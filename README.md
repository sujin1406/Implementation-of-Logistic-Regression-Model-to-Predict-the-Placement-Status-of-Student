# Implementation-of-Logistic-Regression-Model-to-Predict-the-Placement-Status-of-Student

## AIM:
To write a program to implement the the Logistic Regression Model to Predict the Placement Status of Student.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Step 1: Import Required Libraries

Step 2: Load the Dataset

Step 3: Copy Data & Drop Unwanted Columns

Step 4: Check Data Quality

Step 5: Encode Categorical Variables

Step 6: Define Features (X) and Target (y)

Step 7: Split into Training and Testing Sets

Step 8: Build and Train Logistic Regression Model

Step 9: Make Predictions

Step 10: Evaluate the Model

Step 11: Predict for a New Student

## Program:
```
Program to implement the the Logistic Regression Model to Predict the Placement Status of Student.
Developed by: SUJIN M L
RegisterNumber:  212225040435
```
```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("Placement_Data.csv")
print("First 5 rows of the dataset:")
print(data.head())

data1 = data.copy()


data1 = data1.drop(["sl_no", "salary"], axis=1)

print("\nData after dropping 'sl_no' and 'salary':")
print(data1.head())


print("\nChecking for missing values (True = missing):")
print(data1.isnull().any())

print("\nNumber of duplicate rows:")
print(data1.duplicated().sum())


cat_cols = ["gender", "ssc_b", "hsc_b", "hsc_s", 
            "degree_t", "workex", "specialisation", "status"]

le = LabelEncoder()

for col in cat_cols:
    data1[col] = le.fit_transform(data1[col])

print("\nData after Label Encoding:")
print(data1.head())


X = data1.iloc[:, :-1]

y = data1["status"]

print("\nFeatures (X) sample:")
print(X.head())

print("\nTarget (y) sample:")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

print("\nTraining and testing shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

lr = LogisticRegression(solver="liblinear")
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

print("\nPredicted values (y_pred):")
print(y_pred)


accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

new_student = [[1, 80, 1, 90, 1, 1, 90, 1, 0, 85, 1, 85]]

new_prediction = lr.predict(new_student)

print("\nPrediction for new student (0 = Not Placed, 1 = Placed):")
print(new_prediction[0])

```


## Output:
<img width="812" height="348" alt="image" src="https://github.com/user-attachments/assets/f0c8294e-b87e-429d-89ed-e6845953c387" />
<img width="776" height="373" alt="image" src="https://github.com/user-attachments/assets/6e334e30-b366-4b6c-ac8b-6ffd3e0eb6b4" />

<img width="592" height="462" alt="image" src="https://github.com/user-attachments/assets/65be469a-f045-4c4b-8fc6-bb964141f25a" />
<img width="802" height="363" alt="image" src="https://github.com/user-attachments/assets/60b18eaa-d633-477f-9c8e-f5fd222ae882" />

<img width="892" height="543" alt="image" src="https://github.com/user-attachments/assets/8dc0b200-8de1-442a-99d6-d78d37edd9f9" />
<img width="416" height="177" alt="image" src="https://github.com/user-attachments/assets/e086e3a9-e1fa-4816-a15f-5d7a771538a4" />
<img width="807" height="115" alt="image" src="https://github.com/user-attachments/assets/4d5c673a-6877-4590-821b-f0b031873fdd" />
<img width="670" height="317" alt="image" src="https://github.com/user-attachments/assets/1073056f-14cf-42c8-a241-8a2bdc19ae81" />
<img width="1586" height="121" alt="image" src="https://github.com/user-attachments/assets/0b1a70b9-4e83-4c1c-b2aa-2eff2c22a676" />


## Result:
Thus the program to implement the the Logistic Regression Model to Predict the Placement Status of Student is written and verified using python programming.
