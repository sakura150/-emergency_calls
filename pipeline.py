import joblib
from predobrabotka_tekcta import preprocess_text
import numpy as np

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

    def predict(self, raw_text: str) -> dict:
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