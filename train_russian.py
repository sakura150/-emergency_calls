import joblib
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from predobrabotka_tekcta import preprocess_text
import os

print("Загрузка русского датасета...")
df = pl.read_parquet("ru_synthetic_calls.parquet")

# Предобработка русских текстов (упрощенно: очистка + нижний регистр)
# Твой preprocess_text может не поддерживать русский, поэтому напишем свою
import re
def clean_ru(text):
    text = re.sub(r'[^а-яА-ЯёЁ\s]', ' ', text).lower()
    return ' '.join([w for w in text.split() if len(w) > 2])

texts = [clean_ru(t) for t in df['text'].to_list()]
labels = df['is_emergency'].to_numpy()

print("Векторизация TF-IDF...")
vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vec.fit_transform(texts)

print("Обучение LogReg на русском...")
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, stratify=labels, random_state=42)
model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
model.fit(X_train, y_train)

os.makedirs("results", exist_ok=True)
joblib.dump(model, "results/ru_model.pkl")
joblib.dump(vec, "results/ru_vectorizer.pkl")
print("✅ Русская модель сохранена!")