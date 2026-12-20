import re

TRIGGERS_EMERGENCY = ['help', 'kill', 'weapon', 'knife', 'shooting', 'fire', 'blood', 'unconscious', 'choke', 'assault', 'dying', 'gun', 'bleed', 'breath', 'heart attack', 'stroke']
TRIGGERS_HIGH = ['break in', 'break into', 'intruder', 'robbery', 'fight', 'scream', 'threat', 'attack']
TRIGGERS_LOW = ['music', 'noise', 'info', 'how to', 'sanitation', 'parking', 'report']
WEAPONS = ['gun', 'knife', 'weapon', 'pistol', 'rifle']

TRIGGERS_EMERGENCY_RU = ['помогите', 'убивает', 'бьёт', 'бьет', 'задыхаюсь', 'пожар', 'кровь', 'оружие', 'нож', 'пистолет', 'без сознания', 'умирает', 'напали', 'кричит']
TRIGGERS_HIGH_RU = ['драка', 'ломится', 'вор', 'грабят', 'угрожает', 'выстрелы', 'сломал', 'драка', 'ломится', 'крики', 'кричит']
TRIGGERS_LOW_RU = ['музыка', 'шум', 'соседи', 'как вызвать', 'уточнить', 'справка', 'адрес']


def extract_entities(text: str) -> dict:
    text_lower = text.lower()
    
    found_weapons = [w for w in WEAPONS if w in text_lower]
    
    address_match = re.search(r'\b\d{1,5}\s+[a-z]+\s+(street|st|avenue|ave|road|rd|boulevard|blvd)\b', text_lower)
    address = address_match.group(0) if address_match else "Не указан"
    
    return {
        "weapon": ", ".join(found_weapons) if found_weapons else "Не обнаружено",
        "address": address
    }

def get_recommendation(prediction: dict) -> dict:
    text_lower = prediction["raw_text"].lower()
    prob = prediction["probability"]
    
    has_emergency_trigger = any(trigger in text_lower for trigger in TRIGGERS_EMERGENCY)
    has_high_trigger = any(trigger in text_lower for trigger in TRIGGERS_HIGH)
    has_low_trigger = any(trigger in text_lower for trigger in TRIGGERS_LOW)

    text_lower = prediction["raw_text"].lower()
    has_emergency_trigger = any(t in text_lower for t in TRIGGERS_EMERGENCY + TRIGGERS_EMERGENCY_RU)
    has_high_trigger = any(t in text_lower for t in TRIGGERS_HIGH + TRIGGERS_HIGH_RU)
    has_low_trigger = any(t in text_lower for t in TRIGGERS_LOW + TRIGGERS_LOW_RU)
    
    reason = "ML-модель"
    llm_explanation = None
    
    if has_emergency_trigger or prob >= 0.8:
        priority = "Emergency"
        color = "red"
        hint = "Немедленно передать диспетчеру. Прямая угроза жизни."
        show_questionnaire = False
        if has_emergency_trigger: reason = "Правило (триггерные слова)"
    elif has_high_trigger or prob >= 0.4:
        priority = "High"
        color = "orange"
        hint = "Потенциальная угроза. Требуется срочная проверка."
        show_questionnaire = True
        if has_high_trigger: reason = "Правило (триггерные слова)"
    elif has_low_trigger or prob < 0.15:
        priority = "Low / Non-Emergency"
        color = "blue"
        hint = "Не требует срочного вмешательства."
        show_questionnaire = False
        if has_low_trigger: reason = "Правило (триггерные слова)"
    else:
        priority = "Medium"
        color = "yellow"
        hint = "Бытовой конфликт или жалоба. Уточните детали."
        show_questionnaire = True

    if prob < 0.7 and priority != "Low / Non-Emergency":
        llm_explanation = f"**[LLM Qwen]:** Модель не уверена ({prob*100:.1f}%). Возможен скрытый контекст. Рекомендую уточнить детали у звонящего."

    questionnaire = [
        "Угрожает ли что-то жизни прямо сейчас?",
        "Есть ли оружие у нападающего?",
        "Находится ли человек в сознании / дышит?"
    ] if show_questionnaire else []

    return {
        "priority": priority,
        "color": color,
        "hint": hint,
        "questionnaire": questionnaire,
        "triggers_found": [t for t in TRIGGERS_EMERGENCY + TRIGGERS_HIGH if t in text_lower],
        "reason": reason,
        "llm_explanation": llm_explanation,
        "entities": extract_entities(prediction["raw_text"])
    }