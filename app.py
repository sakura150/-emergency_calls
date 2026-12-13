import streamlit as st
import pandas as pd
import os
from datetime import datetime
from pipeline import TriagePipeline
from recommender import get_recommendation

st.set_page_config(page_title="Прототип 911: NLP-Триаж", layout="wide")

@st.cache_resource
def load_pipeline():
    return TriagePipeline()

pipeline = load_pipeline()
LOG_FILE = "call_journal.csv"

st.title("Панель оператора службы спасения")

tab1, tab2 = st.tabs(["Рабочее место оператора", "Отчетность и Журнал"])

with tab1:
    st.markdown("Введите текст обращения для автоматической приоритизации.")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Входящее обращение")
        call_text = st.text_area("Текст звонка (транскрипт):", height=200, 
                                 value="PLEASE HELP, MAN WITH A KNIFE AT 123 MAIN STREET, HE IS THREATENING PEOPLE")
        
        if st.button("Обработать вызов", type="primary"):
            st.session_state['processed'] = True
            st.session_state['pred'] = pipeline.predict(call_text)
            st.session_state['rec'] = get_recommendation(st.session_state['pred'])

    with col2:
        if st.session_state.get('processed'):
            pred = st.session_state['pred']
            rec = st.session_state['rec']
            
            st.subheader("Анализ системы")
            
            st.markdown(f"""
            <div style="background-color:{rec['color']}; padding:20px; border-radius:10px; color:white; text-align:center;">
                <h2 style="margin:0;">ПРИОРИТЕТ: {rec['priority'].upper()}</h2>
                <p style="margin:5px 0 0 0;">Решение: <b>{rec['reason']}</b> | Модель: <b>{pred['model_used']}</b></p>
                <p style="margin:5px 0 0 0;">Уверенность ML: {pred['probability']*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.write("---")
            st.info(f"**Рекомендация:** {rec['hint']}")
            
            # Вывод выделенных сущностей (Требование №3)
            st.markdown("**Извлеченные сущности (NER):**")
            st.write(f"- **Оружие:** {rec['entities']['weapon']}")
            st.write(f"- **Адрес:** {rec['entities']['address']}")
            
            if rec['triggers_found']:
                st.error(f"**Найдены триггерные слова:** {', '.join(rec['triggers_found'])}")
                
            if rec.get('llm_explanation'):
                st.warning(rec['llm_explanation'])
            
            if rec['questionnaire']:
                st.write("---")
                st.markdown("**Опросник (требуется уточнение):**")
                for q in rec['questionnaire']:
                    st.checkbox(q)
            
            st.write("---")
            col_btn1, col_btn2, col_btn3 = st.columns(3)
            
            with col_btn1:
                if st.button("В журнал", width='stretch'):
                    log_data = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "text": pred["raw_text"],
                        "priority": rec["priority"],
                        "model": pred["model_used"],
                        "weapon": rec['entities']['weapon'],
                        "address": rec['entities']['address']
                    }
                    df_log = pd.DataFrame([log_data])
                    if not os.path.exists(LOG_FILE):
                        df_log.to_csv(LOG_FILE, index=False, sep='|')
                    else:
                        df_log.to_csv(LOG_FILE, mode='a', header=False, index=False, sep='|')
                    st.success("Сохранено!")

with tab2:
    st.subheader("Журнал обращений")
    
    if os.path.exists(LOG_FILE):
        try:
            df_journal = pd.read_csv(LOG_FILE, sep='|', on_bad_lines='skip') 
            
            if 'priority' not in df_journal.columns:
                st.error("Обнаружен битый журнал. Пожалуйста, удалите файл call_journal.csv в папке проекта.")
                df_journal = pd.DataFrame()
        except Exception as e:
            st.error(f"Ошибка чтения журнала: {e}")
            df_journal = pd.DataFrame()
            
        if not df_journal.empty:
            st.dataframe(df_journal, width='stretch')
            
            st.subheader("Сводная статистика")
            col_stat1, col_stat2 = st.columns(2)
            with col_stat1:
                st.metric("Всего обработано", len(df_journal))
            with col_stat2:
                emergency_count = len(df_journal[df_journal['priority'].isin(['Emergency', 'High'])])
                st.metric("Высокий приоритет", emergency_count)
                
            st.bar_chart(df_journal['priority'].value_counts())
    else:
        st.info("Журнал пока пуст. Подтвердите хотя бы один вызов на первой вкладке.")