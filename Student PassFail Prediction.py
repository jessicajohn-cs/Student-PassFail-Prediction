import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

X, y = make_classification(
    n_samples=500,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_classes=2,
    random_state=42
)

df = pd.DataFrame(X, columns=['Hours_Studied', 'Attendance'])
df['Passed'] = y

print("=== Student Pass/Fail Prediction ===")
print("First 5 rows of the dataset:")
print(df.head())

X = df[['Hours_Studied', 'Attendance']].values
y = df['Passed'].values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nPredicted values for test set:", y_pred)
print("Accuracy:", round(accuracy, 2))
print("Confusion Matrix:\n", cm)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Student Pass/Fail')
plt.show()


plt.figure(figsize=(8,6))
passed_colors = ['#1f77b4', '#ff7f0e']  
for i, label in enumerate(['Fail', 'Pass']):
    plt.scatter(
        df[df['Passed'] == i]['Hours_Studied'] + np.random.uniform(-0.05,0.05,len(df[df['Passed']==i])),
        df[df['Passed'] == i]['Attendance'] + np.random.uniform(-0.05,0.05,len(df[df['Passed']==i])),
        color=passed_colors[i],
        label=label,
        alpha=0.7,
        edgecolor='k',
        s=80
    )

plt.xlabel('Hours Studied')
plt.ylabel('Attendance')
plt.title('Student Pass/Fail Distribution')
plt.legend(title='Outcome')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
