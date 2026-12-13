import joblib
import polars as pl
from sentence_transformers import SentenceTransformer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
import os

print("Загрузка данных и SBERT (займет около минуты)...")
df = pl.read_parquet("911_cleaned_all.parquet")
df = df.filter(pl.col('priority').is_not_null() & (pl.col('priority') != 'Out of Service'))
df = df.with_columns(pl.when(pl.col('priority').is_in(['Emergency', 'High'])).then(1).otherwise(0).alias('is_emergency'))

texts = df['description_clean'].to_list()
labels = df['is_emergency'].to_numpy()

X_train_text, _, y_train, _ = train_test_split(texts, labels, test_size=0.9, stratify=labels, random_state=42)

print("Генерация эмбеддингов...")
sbert = SentenceTransformer('all-MiniLM-L6-v2')
X_train_emb = sbert.encode(X_train_text, batch_size=64)

print("Обучение SVM...")
svm = LinearSVC(class_weight='balanced', dual='auto', max_iter=2000, random_state=42)
svm.fit(X_train_emb, y_train)

os.makedirs("results", exist_ok=True)
joblib.dump(svm, "results/base_svm_sbert.pkl")
print("Базовая модель сохранена: results/base_svm_sbert.pkl")