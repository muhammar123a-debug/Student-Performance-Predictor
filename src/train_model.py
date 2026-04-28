import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

file_path = "D:/Projects/Student Exam Score Prediction/data/student_habits_performance.csv"
df = pd.read_csv(file_path)

with open('preprocessor.pkl','rb') as f:
    scaler = pickle.load(f)

feature = ['study_hours_per_day', 'attendance_percentage', 'sleep_hours', 'mental_health_rating', 'social_media_hours']
X = df[feature]
y = df['exam_score']

X_scaled = scaler.transform(X)


model = LinearRegression()
model.fit(X_scaled, y)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

predictions = model.predict(X_scaled)
print("Model Accuracy (R2 Score):", r2_score(y, predictions))