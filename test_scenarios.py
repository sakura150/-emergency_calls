from pipeline import TriagePipeline
from recommender import get_recommendation

def run_tests():
    pipeline = TriagePipeline()
    
    test_cases = [
        {"text": "SHOOTING IN THE PARK, MAN WITH A GUN", "expected": "Emergency"},
        {"text": "FIRE IN APARTMENT BUILDING, PEOPLE INSIDE", "expected": "Emergency"},
        {"text": "Someone is trying to break into my house", "expected": "High"},
        {"text": "Loud music from the neighbors upstairs", "expected": "Low / Non-Emergency"},
        {"text": "How can I get a copy of a police report?", "expected": "Low / Non-Emergency"},
    ]
    
    print("внутренне тестирование прототипа\n")
    passed = 0
    
    for i, case in enumerate(test_cases, 1):
        pred = pipeline.predict(case["text"])
        rec = get_recommendation(pred)
        
        status = "PASS" if rec["priority"] == case["expected"] else "FAIL"
        if status == "PASS": passed += 1
        
        print(f"Тест {i}: [{status}]")
        print(f"  Текст: {case['text']}")
        print(f"  Ожидалось: {case['expected']}")
        print(f"  Получено:  {rec['priority']} (Уверенность: {pred['probability']:.2f})")
        print(f"  Рекомендация: {rec['hint']}")
        print("-" * 50)
        
    print(f"\nИТОГО: {passed}/{len(test_cases)} тестов пройдено успешно.")

if __name__ == "__main__":
    run_tests()