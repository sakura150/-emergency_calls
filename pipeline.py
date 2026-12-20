import joblib
from predobrabotka_tekcta import preprocess_text
import numpy as np
import re

class TriagePipeline:
    def __init__(self):
        self.vectorizer = joblib.load("data_splits/tfidf_vectorizer.pkl")
        self.reserve_model = joblib.load("results/prototype_model.pkl") 
        
        try:
            from sentence_transformers import SentenceTransformer
            self.sbert = SentenceTransformer('all-MiniLM-L6-v2')
            self.base_model = joblib.load("results/base_svm_sbert.pkl")
            self.use_sbert = True
            print("Базовая модель (SVM+SBERT) загружена.")
        except Exception as e:
            self.use_sbert = False
            print(f"SBERT недоступен. Используется резервная модель (LogReg+TF-IDF).")

        try:
            self.ru_vectorizer = joblib.load("results/ru_vectorizer.pkl")
            self.ru_model = joblib.load("results/ru_model.pkl")
            print("Русская модель загружена.")
        except Exception:
            self.ru_vectorizer = None
            self.ru_model = None
            print("Русская модель не найдена. Русский язык не поддерживается.")


    def _detect_lang(self, text: str) -> str:
        if re.search('[а-яА-ЯёЁ]', text):
            return 'ru'
        return 'en'
     
    def predict(self, raw_text: str) -> dict:
        lang = self._detect_lang(raw_text)
        
        if lang == 'ru' and self.ru_model is not None:
            # Обработка на русском
            clean = re.sub(r'[^а-яА-ЯёЁ\s]', ' ', raw_text).lower()
            clean = ' '.join([w for w in clean.split() if len(w) > 2])
            features = self.ru_vectorizer.transform([clean])
            proba = self.ru_model.predict_proba(features)[0][1]
            return {
                "raw_text": raw_text,
                "clean_text": clean,
                "probability": float(proba),
                "model_used": "LogReg + TF-IDF (RU)"
            }
        clean_text = preprocess_text(raw_text)
        
        model_used = "Не определена"
        proba = 0.0
        
        if self.use_sbert:
            try:
                emb = self.sbert.encode([clean_text])
                proba = self.base_model.decision_function(emb)[0]
                proba = 1 / (1 + np.exp(-proba))
                model_used = "SVM + SBERT (Базовая)"
           
            except Exception as e:
                self.use_sbert = False
                print(f"SBERT недоступен: {e}") 
                
        if not self.use_sbert:
            features = self.vectorizer.transform([clean_text])
            proba = self.reserve_model.predict_proba(features)[0][1]
            model_used = "LogReg + TF-IDF (Резервная)"
            
        return {
            "raw_text": raw_text,
            "clean_text": clean_text,
            "probability": float(proba),
            "model_used": model_used 
        }