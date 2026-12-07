from __future__ import annotations

import html
import io
import json
import math
import os
import re
import time
import unicodedata
from typing import Any

import streamlit as st

APP_TITLE = "StudyBloom | Образовательная платформа"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"
MAX_MATERIAL_LENGTH = 10_000_000 
MAX_CHUNK_LENGTH = 3_000 

DEMO_QUIZ: dict[str, Any] = {
    "title": "Демонстрационный тест: основы информатики",
    "notice": "Это пример для проверки интерфейса.",
    "questions": [
        {
            "question": "Что такое алгоритм?",
            "options": [
                "Последовательность команд для решения задачи",
                "Устройство для хранения информации",
                "Язык программирования",
                "Операционная система",
            ],
            "correct_index": 0,
            "explanation": "Алгоритм — это конечная и понятная последовательность действий.",
        }
    ],
}

def normalize_for_match(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = re.sub(r"[^\w\s]", "", normalized)
    return re.sub(r"\s+", " ", normalized).strip()

def is_excerpt_valid(excerpt: str, material: str) -> bool:
    norm_ex = normalize_for_match(excerpt)
    if not norm_ex: return False
    if norm_ex in material: return True
    ex_words = set(norm_ex.split())
    mat_words = set(material.split())
    if not ex_words: return False
    overlap = len(ex_words.intersection(mat_words))
    return (overlap / len(ex_words)) >= 0.7

def validate_quiz(data: Any, material: str, requested_count: int) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("ИИ вернул ответ в неожиданном формате.")
    title = data.get("title", "Учебный тест")
    questions = data.get("questions")
    notice = data.get("notice", "")
    if not isinstance(questions, list) or not questions:
        raise ValueError("ИИ не смог составить вопросы.")

    normalized_material = normalize_for_match(material)
    checked_questions: list[dict[str, Any]] = []
    rejected_count = 0

    for question in questions:
        if not isinstance(question, dict): continue
        text = question.get("question", "")
        options = question.get("options", [])
        correct_index = question.get("correct_index", -1)
        explanation = question.get("explanation", "")
        source_excerpt = question.get("source_excerpt", "")

        if not text.strip() or len(options) != 4: rejected_count += 1; continue
        try: correct_index = int(correct_index)
        except: rejected_count += 1; continue
        if correct_index not in range(4): rejected_count += 1; continue
            
        cleaned_excerpt = str(source_excerpt).strip()
        is_verified = is_excerpt_valid(cleaned_excerpt, normalized_material)
        cleaned_options = [o.strip().capitalize().rstrip(".,") for o in options if isinstance(o, str)]
        if len(cleaned_options) != 4: rejected_count += 1; continue

        checked_questions.append({
            "question": text.strip(),
            "options": cleaned_options,
            "correct_index": correct_index,
            "explanation": str(explanation).strip(),
            "source_excerpt": cleaned_excerpt,
            "is_verified": is_verified
        })
        if len(checked_questions) >= requested_count: break

    if not checked_questions:
        raise ValueError("Модель ответила, но вопросы не прошли проверку.")
    
    notices = [notice] if notice else []
    if rejected_count: notices.append(f"Исключено некорректных вопросов: {rejected_count}.")

    return {"title": title.strip(), "notice": " ".join(notices), "questions": checked_questions}

def generate_quiz_with_ollama(material: str, question_count: int, difficulty: str, model: str, base_url: str) -> dict[str, Any]:
    try:
        from openai import OpenAI
        import httpx
    except ImportError:
        raise RuntimeError("Установите библиотеки: py -m pip install openai httpx")

    system_prompt = """
Ты — методист. Составь тест строго по тексту.
ПРАВИЛА:
1. Каждый правильный ответ должен прямо подтверждаться текстом.
2. Для каждого вопроса приведи source_excerpt — ОДНО короткое предложение из текста. Скопируй его ДОСЛОВНО.
3. correct_index — это число от 0 до 3 (где 0 — это первый вариант, 3 — четвертый).
4. Пиши ВСЁ ТОЛЬКО НА РУССКОМ ЯЗЫКЕ.
5. Верни ТОЛЬКО валидный JSON без Markdown.

Структура:
{
  "title": "Название теста",
  "questions": [
    {
      "question": "Текст вопроса",
      "options": ["Вариант 1", "Вариант 2", "Вариант 3", "Вариант 4"],
      "correct_index": 0,
      "explanation": "Объяснение",
      "source_excerpt": "Точная цитата"
    }
  ]
}
""".strip()

    user_prompt = f"/no_think\nКоличество вопросов: {question_count}.\nСложность: {difficulty}.\n\nТЕКСТ:\n{material}"
    custom_http_client = httpx.Client(proxy=None, trust_env=False)

    client = OpenAI(
        api_key="ollama", base_url=base_url.rstrip("/") + "/",
        http_client=custom_http_client, timeout=900.0, max_retries=3,
    )

    try:
        response = client.chat.completions.create(
            model=model, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.1, max_tokens=4000, response_format={"type": "json_object"},
            extra_body={"keep_alive": -1, "options": {"num_ctx": 2048, "repeat_penalty": 1.15}}
        )
        output_text = response.choices[0].message.content
    except Exception as exc:
        if "503" in str(exc): raise RuntimeError("Ошибка 503: Модель загружается или включен VPN/Прокси.")
        raise RuntimeError(f"Ошибка Ollama: {exc}")

    if not output_text: raise RuntimeError("Модель вернула пустой ответ.")
    output_text = re.sub(r"<think>.*?</think>", "", str(output_text), flags=re.DOTALL).strip()
    start, end = output_text.find("{"), output_text.rfind("}")
    if start != -1 and end > start: output_text = output_text[start:end+1]

    try:
        parsed = json.loads(output_text)
    except json.JSONDecodeError:
        raise RuntimeError("Модель вернула сломанный JSON.")

    return validate_quiz(parsed, material=material, requested_count=question_count)

def extract_uploaded_material(uploaded_file: Any) -> str:
    filename = str(getattr(uploaded_file, "name", "document")).lower()
    file_bytes = uploaded_file.getvalue()
    if filename.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n\n".join([p.extract_text() or "" for p in reader.pages if p.extract_text()])
    if filename.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        text_parts = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(text_parts)
    raise ValueError("Поддерживаются только PDF и DOCX.")

def split_material_into_chunks(material: str, max_chunks: int) -> list[str]:
    if not material.strip(): return []
    text = re.sub(r'\s+', ' ', material).strip()
    all_chunks, start = [], 0
    while start < len(text):
        proposed = min(len(text), start + MAX_CHUNK_LENGTH)
        if proposed < len(text):
            search_start = min(proposed, start + int(MAX_CHUNK_LENGTH * 0.6))
            boundary = text.rfind(".", search_start, proposed)
            if boundary == -1: boundary = text.rfind(" ", search_start, proposed)
            end = boundary + 1 if boundary > start else proposed
        else: end = proposed
        fragment = text[start:end].strip()
        if fragment: all_chunks.append(fragment)
        start = end
    if len(all_chunks) <= max_chunks: return all_chunks
    if max_chunks <= 1: return [all_chunks[0]]
    indexes = [round(i * (len(all_chunks) - 1) / (max_chunks - 1)) for i in range(max_chunks)]
    return [all_chunks[i] for i in indexes]

def generate_quiz_from_large_material(material: str, question_count: int, difficulty: str, model: str, base_url: str, progress_callback: Any = None) -> dict[str, Any]:
    chunks = split_material_into_chunks(material, max_chunks=question_count)
    base_count, remainder = divmod(question_count, len(chunks))
    all_questions, notices, title = [], [], "Учебный тест"

    for index, chunk in enumerate(chunks):
        req_count = base_count + (1 if index < remainder else 0)
        if progress_callback: progress_callback(index, len(chunks))
        try:
            part_quiz = generate_quiz_with_ollama(chunk, req_count, difficulty, model, base_url)
            if index == 0 and part_quiz.get("title"): title = part_quiz["title"]
            all_questions.extend(part_quiz.get("questions", []))
        except Exception as exc:
            notices.append(f"Фрагмент {index + 1} пропущен: {exc}")
            continue
    if progress_callback: progress_callback(len(chunks), len(chunks))
    if not all_questions: raise ValueError(" ".join(notices))
    return {"title": title, "notice": " ".join(notices), "questions": all_questions[:question_count]}

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="wide")
    
    # --- ДИЗАЙН В СТИЛЕ NOVA EDU (АКАДЕМИЧЕСКИЙ И СОВРЕМЕННЫЙ) ---
    st.markdown(
        """
        <style>
        /* Цвета: Кремовый фон, Темно-синий текст, Терракотовый акцент */
        :root {
            --bg-color: #FAF8F5;
            --text-main: #1A202C;
            --text-muted: #4A5568;
            --primary: #D97757; /* Терракотовый/Оранжевый */
            --primary-hover: #C46343;
            --card-bg: #FFFFFF;
            --border: #E2E8F0;
        }
        
        .stApp { background-color: var(--bg-color); }
        
        h1, h2, h3, h4 { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; color: var(--text-main); font-weight: 700; }
        p, li, div { font-family: 'Segoe UI', Arial, sans-serif; color: var(--text-main); }
        
        /* Hero-секция (как на картинке) */
        .hero-container {
            padding: 3rem 2rem;
            background-color: #FFFDF9;
            border-radius: 16px;
            margin-bottom: 2rem;
            border: 1px solid var(--border);
            box-shadow: 0 4px 20px rgba(0,0,0,0.03);
        }
        .hero-title { font-size: 3.2rem; line-height: 1.1; margin-bottom: 1rem; color: var(--text-main); }
        .hero-text { font-size: 1.2rem; color: var(--text-muted); margin-bottom: 2rem; max-width: 600px; }
        
        /* Кнопки */
        .stButton > button {
            background-color: var(--primary); color: white; border-radius: 8px; border: none;
            padding: 0.6rem 2rem; font-weight: 600; font-size: 1rem; transition: all 0.2s; width: 100%;
        }
        .stButton > button:hover { background-color: var(--primary-hover); color: white; }
        
        /* Карточки преимуществ (соцдоказательство / фичи) */
        .feature-card {
            background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px;
            padding: 1.5rem; text-align: center; height: 100%; box-shadow: 0 2px 10px rgba(0,0,0,0.02);
        }
        .feature-icon { font-size: 2rem; margin-bottom: 1rem; }
        .feature-title { font-weight: 700; font-size: 1.1rem; margin-bottom: 0.5rem; }
        .feature-desc { font-size: 0.9rem; color: var(--text-muted); }

        /* Контейнеры для форм и тестов */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--card-bg); border: 1px solid var(--border); 
            border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.02);
        }
        
        /* Вопросы */
        .question-title { font-size: 1.1rem; font-weight: 600; margin-bottom: 1rem; color: var(--text-main); }
        .stRadio > div { gap: 0.5rem; }
        .stRadio label { background: #F8FAFC; padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid var(--border); }
        
        /* Прячем дефолтный Streamlit-хедер */
        header { visibility: hidden; }
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # --- SIDEBAR (Настройки) ---
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3413/3413587.png", width=60) # Иконка книги
        st.markdown("### Настройки системы")
        mode = st.radio("Режим", ["Демонстрация", "Локальный ИИ (Ollama)"])
        model, ollama_url = "qwen3:8b", "http://127.0.0.1:11434/v1"
        if mode == "Локальный ИИ (Ollama)":
            model = st.text_input("Модель", value="qwen3:8b")
            st.caption("Требуется запущенная Ollama и отключенный VPN.")
        st.divider()
        st.markdown("**StudyBloom v2.0**\nBig Data Edition")

    # --- HERO SECTION ---
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-title">Study Skills.<br>Build Your Future.</div>
            <div class="hero-text">Загружайте лекции, книги и конспекты. Наша локальная нейросеть мгновенно проанализирует текст и создаст тесты для проверки знаний.</div>
        </div>
        """, unsafe_allow_html=True
    )

    # --- FEATURE CARDS (3 columns) ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class="feature-card"><div class="feature-icon">📚</div><div class="feature-title">Любой объем</div><div class="feature-desc">Поддержка файлов до 10 миллионов символов с умной нарезкой данных.</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="feature-card"><div class="feature-icon">🧠</div><div class="feature-title">Умный ИИ</div><div class="feature-desc">Нейросеть Qwen3 находит точные ответы и подкрепляет их цитатами.</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="feature-card"><div class="feature-icon">🔒</div><div class="feature-title">100% Приватность</div><div class="feature-desc">Все вычисления проходят на вашем компьютере. Данные не уходят в сеть.</div></div>""", unsafe_allow_html=True)

    st.write("")
    st.write("")

    # --- ФОРМА ЗАГРУЗКИ ---
    st.markdown("### Начните обучение")
    with st.container(border=True):
        col_upload, col_settings = st.columns([2, 1])
        
        with col_upload:
            uploaded_file = st.file_uploader("Загрузите файл лекции (PDF или DOCX)", type=["pdf", "docx"])
            pasted_text = st.text_area("Или вставьте текст вручную", height=100)
        
        with col_settings:
            q_count = st.number_input("Кол-во вопросов", min_value=3, max_value=15, value=5)
            diff = st.selectbox("Сложность", ["Лёгкая", "Средняя", "Сложная"], index=1)
        
        material = ""
        if uploaded_file:
            try: 
                material += extract_uploaded_material(uploaded_file)
                st.success(f"Файл прочитан! Символов: {len(material):,}")
            except Exception as e: st.error(f"Ошибка файла: {e}")
        if pasted_text: material += "\n" + pasted_text

        generate_clicked = st.button("Сгенерировать тест")

    if generate_clicked:
        if not material.strip():
            st.error("Добавьте учебный материал.")
        elif mode == "Демонстрация":
            st.session_state["quiz"] = DEMO_QUIZ
            st.rerun()
        else:
            progress_bar = st.progress(0, text="Подготовка...")
            status_text = st.empty()
            def update_progress(done, total):
                progress_bar.progress(done / total if total else 0, text=f"Анализ фрагмента {done+1} из {total}...")
            try:
                res = generate_quiz_from_large_material(material, int(q_count), diff, model, ollama_url, progress_callback=update_progress)
                st.session_state["quiz"] = res
                progress_bar.progress(1.0, text="Готово!")
                status_text.empty()
                st.rerun()
            except Exception as e:
                progress_bar.empty()
                status_text.empty()
                st.error(f"Ошибка: {e}")

    # --- ОТОБРАЖЕНИЕ ТЕСТА ---
    if "quiz" in st.session_state:
        quiz = st.session_state["quiz"]
        st.write("")
        st.divider()
        st.markdown(f"## {quiz['title']}")
        if quiz.get("notice"): st.info(quiz["notice"])
        
        with st.form("quiz_form"):
            answers = []
            for i, q in enumerate(quiz["questions"]):
                with st.container(border=True):
                    st.markdown(f"<div class='question-title'>{i+1}. {q['question']}</div>", unsafe_allow_html=True)
                    ans = st.radio("Выберите ответ:", q["options"], key=f"q_{i}", index=None, label_visibility="collapsed")
                    answers.append(ans)
            
            submitted = st.form_submit_button("Проверить результаты")
            
            if submitted:
                if None in answers:
                    st.warning("Ответьте на все вопросы.")
                else:
                    score = 0
                    st.divider()
                    st.markdown("### Результаты")
                    for i, q in enumerate(quiz["questions"]):
                        correct_idx = q["correct_index"]
                        if answers[i] == q["options"][correct_idx]:
                            score += 1
                            st.success(f"Вопрос {i+1}: Верно. {q.get('explanation', '')}")
                        else:
                            st.error(f"Вопрос {i+1}: Неверно. Правильный ответ: {q['options'][correct_idx]}")
                        
                        if q.get("source_excerpt"):
                            with st.expander("Показать фрагмент источника"):
                                st.info(q["source_excerpt"])
                    
                    st.metric("Итоговый балл", f"{score} из {len(quiz['questions'])}")

        if st.button("Создать новый тест"):
            del st.session_state["quiz"]
            st.rerun()

if __name__ == "__main__":
    main()