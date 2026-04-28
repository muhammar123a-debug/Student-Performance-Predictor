import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle


file_path = "D:/Projects/Student Exam Score Prediction/data/student_habits_performance.csv"
df = pd.read_csv(file_path)

df[['parental_education_level']] = df[['parental_education_level']].fillna('Unknown')

features = [
    'study_hours_per_day', 
    'attendance_percentage', 
    'sleep_hours', 
    'mental_health_rating',
    'social_media_hours'
]

X = df[features]
y = df['exam_score']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)

with open('preprocessor.pkl','wb') as f:
    pickle.dump(scaler, f)

print("Feature Selected: ", features)
print("Preprocessing complete and saved data")
print("X_train shape: ", X_train_scaled.shape)
