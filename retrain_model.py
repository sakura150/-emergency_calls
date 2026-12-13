import joblib
from sklearn.linear_model import LogisticRegression
import os

print("Загрузка данных...")
X_train, y_train = joblib.load("data_splits/train.pkl")

print("Обучение модели...")
model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("Сохранение модели...")
os.makedirs("results", exist_ok=True)
joblib.dump(model, "results/prototype_model.pkl")
print("Готово! Модель сохранена в results/prototype_model.pkl")