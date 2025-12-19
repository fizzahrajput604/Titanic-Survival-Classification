import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# DATASET LOAD

df = pd.read_csv("titanic.csv")
df.head()

# DATASET INFO CHECK
df.info()
df.isnull().sum()

# DATA CLEANING

# Fill Missing Age With Mean
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Fill Missing Fare  With Mean
df['Fare'] = df['Fare'].fillna(df['Fare'].mean())


# Fill missing Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Convert Embarked to numeric
df['Embarked'] = df['Embarked'].map({
    'S': 0,
    'C': 1,
    'Q': 2
})
# Convert Sex To Numeric
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Drop Unnecessary Columns
df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True)
print(df.isnull().sum())
print(df.head())

# FEATURES & TARGET
# (feature and target selection, where independent variables (X) and dependent variable (y) are separated for model training.)
X = df.drop("Survived", axis=1)
Y = df['Survived']

# TRAIN TEST SPLIT  
#(This step does not produce a visible output. It splits the dataset into training and testing sets stored in variables.)
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# MODEL(Logistic Regression)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# PREDICTION
Y_pred = model.predict(X_test)

# MODEL EVALUTION
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
accuracy = accuracy_score(Y_test, Y_pred)
print("Accuracy:", accuracy)

print(confusion_matrix(Y_test, Y_pred))
print(classification_report(Y_test, Y_pred))


# ACTUAL VS PREDICTION SURVIVAL HEATMAP

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(Y_test, Y_pred)

plt.figure()
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix Heatmap")
plt.show()