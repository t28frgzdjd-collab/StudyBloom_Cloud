from __future__ import annotations

import html
import io
import json
import math
import os
import re
import time
import unicodedata
from pathlib import Path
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
            "source_excerpt": "Алгоритм — это конечная и понятная последовательность действий.",
            "is_verified": True,
        }
    ],
}

class _LocalFile:
    """Минимальная замена UploadedFile для файла, прочитанного по локальному пути."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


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
    # Some browsers send a trailing space or zero-width char after the
    # extension; Streamlit may reject such names before our code even runs.
    filename = re.sub(r"[\s\u200b\u200c\u200d\ufeff]+$", "", filename)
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


MODES = ("Локальный ИИ (Ollama)", "Демонстрация")
LOCAL_MODE, DEMO_MODE = MODES

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Inter+Tight:wght@500;600&display=swap');

:root {
  --sb-bg: #FAF8F5;
  --sb-surface: #FFFDF9;
  --sb-deep: #F2EBE1;
  --sb-ink: #1A202C;
  --sb-muted: #5B6472;
  --sb-line: #E5DFD3;
  --sb-line-strong: #CFC6B6;
  --sb-accent: #D97757;
  --sb-accent-hover: #CE6A48;
  --sb-accent-strong: #BE5C3B;
  --sb-accent-text: #A8502F;
  --sb-wash: #F8E9E1;
  --sb-sage: #3F7A5A;
  --sb-display: "Inter Tight", "Inter", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
  --sb-sans: "Inter", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
  --sb-mono: "SFMono-Regular", ui-monospace, "Cascadia Mono", Consolas, "Liberation Mono", monospace;
}

html, body, .stApp { background: var(--sb-bg) !important; }
.stApp { color: var(--sb-ink); }

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
#MainMenu,
footer:not(.app-footer) { display: none !important; }

[data-testid="stMainBlockContainer"],
.block-container {
  max-width: 1120px !important;
  padding: 20px 32px 64px !important;
}

.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3 {
  font-family: var(--sb-display) !important;
  color: var(--sb-ink) !important;
  letter-spacing: -0.035em !important;
}

/* ---------- top bar ---------- */

.app-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--sb-line);
  margin-bottom: 34px;
}
.app-brand {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  font-family: var(--sb-display);
  font-size: 21px;
  font-weight: 600;
  letter-spacing: -0.03em;
  color: var(--sb-ink);
  text-decoration: none !important;
}
.app-mark { display: inline-flex; color: var(--sb-accent); }
.app-mark svg { width: 20px; height: 20px; display: block; }
.app-topmeta { display: flex; align-items: center; gap: 14px; }
.app-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 10px;
  border: 1px solid var(--sb-line);
  border-radius: 999px;
  background: var(--sb-surface);
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  white-space: nowrap;
}
.app-dot { width: 5px; height: 5px; border-radius: 50%; background: var(--sb-line-strong); }
.app-chip.is-on .app-dot,
.app-status.is-on .app-dot { background: var(--sb-sage); }
.app-chip.is-off .app-dot,
.app-status.is-off .app-dot { background: var(--sb-accent); }
.app-toplink {
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.app-home {
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.08em;
  line-height: 1.4;
  text-transform: uppercase;
  text-decoration: none !important;
  border-bottom: 1px solid var(--sb-line-strong);
  padding-bottom: 2px;
  white-space: nowrap;
}
.app-home:hover { color: var(--sb-ink); border-color: var(--sb-ink); }

/* ---------- hero ---------- */

.app-hero { padding: 8px 0 4px; }
.app-eyebrow {
  display: flex;
  align-items: center;
  gap: 11px;
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 10px;
  letter-spacing: 0.13em;
  line-height: 1.5;
  text-transform: uppercase;
}
.app-eyebrow::before { content: ""; width: 22px; height: 1px; flex: none; background: var(--sb-line-strong); }
.app-eyebrow-num { color: var(--sb-accent-text); }

.app-title {
  max-width: 20ch;
  margin: 20px 0 18px !important;
  font-family: var(--sb-display) !important;
  font-size: clamp(2.45rem, 5vw, 3.9rem) !important;
  font-weight: 600 !important;
  line-height: 0.98 !important;
  letter-spacing: -0.05em !important;
  color: var(--sb-ink) !important;
}
.app-title em { font-style: normal; color: var(--sb-accent-strong); }

.app-lead {
  max-width: 52ch;
  color: var(--sb-muted) !important;
  font-family: var(--sb-sans);
  font-size: 16px;
  line-height: 1.7;
}
.app-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 14px 20px; margin-top: 28px; }
.app-meta { color: var(--sb-muted); font-family: var(--sb-mono); font-size: 9.5px; letter-spacing: 0.08em; text-transform: uppercase; }

.app-card {
  padding: 20px;
  border: 1px solid var(--sb-line);
  border-radius: 14px;
  background: var(--sb-surface);
  box-shadow: 0 24px 50px -46px rgba(26, 32, 44, 0.45);
}
.app-card-label {
  margin-bottom: 10px !important;
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.app-spec {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 18px;
  padding: 11px 0;
  border-top: 1px solid var(--sb-line);
  font-size: 13px;
  line-height: 1.45;
}
.app-spec span { color: var(--sb-muted); }
.app-spec strong { color: var(--sb-ink); font-weight: 500; text-align: right; }
.app-status {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-top: 14px;
  padding-top: 13px;
  border-top: 1px solid var(--sb-line);
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.app-card-hint {
  margin-top: 12px !important;
  color: var(--sb-muted) !important;
  font-size: 11.5px;
  line-height: 1.55;
}

/* ---------- section heads ---------- */

.app-section-head { margin: 2px 0 20px; }
.app-section-head h2,
.app-quiz-title {
  max-width: 22ch;
  margin: 12px 0 8px !important;
  font-family: var(--sb-display) !important;
  font-size: clamp(1.85rem, 3.6vw, 2.65rem) !important;
  font-weight: 600 !important;
  line-height: 1.04 !important;
  letter-spacing: -0.045em !important;
  color: var(--sb-ink) !important;
}
.app-section-head p:not(.app-eyebrow) {
  max-width: 55ch;
  color: var(--sb-muted) !important;
  font-size: 14px;
  line-height: 1.65;
}
.app-quiz-head { margin: 4px 0 20px; }
.app-quiz-title { max-width: 26ch; font-size: clamp(2rem, 3.8vw, 2.8rem) !important; }
.app-quiz-meta {
  color: var(--sb-muted) !important;
  font-family: var(--sb-mono);
  font-size: 9.5px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.app-notice {
  margin: 0 0 18px;
  padding: 12px 15px;
  border-left: 2px solid var(--sb-accent);
  background: var(--sb-deep);
  color: var(--sb-muted);
  font-size: 12.5px;
  line-height: 1.6;
}

/* ---------- Streamlit widgets ---------- */

[data-testid="stWidgetLabel"] p {
  margin-bottom: 3px !important;
  color: var(--sb-muted) !important;
  font-family: var(--sb-sans) !important;
  font-size: 11.5px !important;
  font-weight: 500 !important;
  letter-spacing: 0.01em !important;
}

[data-testid="stTextAreaRootElement"],
[data-testid="stNumberInputContainer"],
[data-testid="stTextInputRootElement"],
[data-testid="stSelectbox"] [role="group"] {
  border: 1px solid var(--sb-line) !important;
  border-radius: 8px !important;
  background: var(--sb-surface) !important;
  box-shadow: none !important;
}
[data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within {
  border-color: var(--sb-accent) !important;
  box-shadow: 0 0 0 3px rgba(217, 119, 87, 0.13) !important;
}
[data-testid="stTextAreaRootElement"] textarea,
[data-testid="stNumberInputContainer"] input,
[data-testid="stTextInputField"],
[data-testid="stSelectbox"] input {
  background: transparent !important;
  color: var(--sb-ink) !important;
  font-family: var(--sb-sans) !important;
  font-size: 14px !important;
}
[data-testid="stTextAreaRootElement"] textarea::placeholder { color: #8B93A0 !important; }
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {
  border: 0 !important;
  background: transparent !important;
  color: var(--sb-muted) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] div { color: var(--sb-ink) !important; }
[data-baseweb="popover"] [role="listbox"] {
  border: 1px solid var(--sb-line) !important;
  border-radius: 10px !important;
  background: var(--sb-surface) !important;
}
[data-baseweb="popover"] [role="option"] {
  color: var(--sb-ink) !important;
  font-family: var(--sb-sans) !important;
  font-size: 13px !important;
}
[data-baseweb="popover"] [role="option"]:hover { background: var(--sb-deep) !important; }

[data-testid="stFileUploader"] { margin-top: 2px; }
[data-testid="stFileUploaderDropzone"] {
  padding: 15px !important;
  border: 1px dashed var(--sb-line-strong) !important;
  border-radius: 10px !important;
  background: var(--sb-surface) !important;
  transition: border-color 0.2s;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--sb-accent) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { color: var(--sb-muted) !important; }
[data-testid="stFileUploaderDropzone"] button {
  min-height: 34px !important;
  padding-inline: 13px !important;
  border: 1px solid var(--sb-line-strong) !important;
  border-radius: 7px !important;
  background: transparent !important;
  color: var(--sb-ink) !important;
  font-family: var(--sb-sans) !important;
  font-size: 12px !important;
  font-weight: 500 !important;
}
[data-testid="stFileUploaderDropzone"] button:hover { border-color: var(--sb-ink) !important; }

.stApp .stButton > button,
.stApp [data-testid="stFormSubmitButton"] > button,
.stApp .stDownloadButton > button {
  min-height: 46px !important;
  border-radius: 8px !important;
  font-family: var(--sb-sans) !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  box-shadow: none !important;
  transition: background 0.2s, border-color 0.2s, color 0.2s !important;
}
.stApp .stButton > button[kind="primary"],
.stApp [data-testid="stFormSubmitButton"] > button {
  border: 1px solid var(--sb-accent) !important;
  background: var(--sb-accent) !important;
  color: var(--sb-ink) !important;
}
.stApp .stButton > button[kind="primary"]:hover,
.stApp [data-testid="stFormSubmitButton"] > button:hover {
  border-color: var(--sb-accent-hover) !important;
  background: var(--sb-accent-hover) !important;
  color: var(--sb-ink) !important;
}
.stApp .stButton > button[kind="secondary"],
.stApp .stDownloadButton > button {
  border: 1px solid var(--sb-line-strong) !important;
  background: transparent !important;
  color: var(--sb-ink) !important;
}
.stApp .stButton > button[kind="secondary"]:hover,
.stApp .stDownloadButton > button:hover {
  border-color: var(--sb-ink) !important;
  background: var(--sb-surface) !important;
}
.stApp button:focus-visible { outline: 2px solid var(--sb-ink) !important; outline-offset: 2px !important; }

[data-testid="stRadio"] { width: 100% !important; }
[data-testid="stElementContainer"][class*="st-key-q_"] { width: 100% !important; }
[data-testid="stRadio"] > div,
[data-testid="stRadioGroup"] > div { width: 100% !important; }
[data-testid="stRadio"] [role="radiogroup"] {
  display: flex !important;
  flex-direction: column !important;
  gap: 8px !important;
  width: 100% !important;
}
label[data-testid="stRadioOption"] {
  width: 100% !important;
  padding: 10px 12px !important;
  border: 1px solid var(--sb-line) !important;
  border-radius: 8px !important;
  background: #FFFFFF !important;
  transition: border-color 0.2s, background 0.2s !important;
}
label[data-testid="stRadioOption"]:hover { border-color: var(--sb-line-strong) !important; }
label[data-testid="stRadioOption"][data-selected="true"] {
  border-color: var(--sb-accent) !important;
  background: var(--sb-wash) !important;
}
label[data-testid="stRadioOption"] p {
  color: var(--sb-ink) !important;
  font-size: 13.5px !important;
  line-height: 1.5 !important;
}
label[data-testid="stRadioOption"] > div > div:first-child {
  border-color: var(--sb-line-strong) !important;
}
label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
  border-color: var(--sb-accent) !important;
}
label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {
  background: var(--sb-accent) !important;
}

.st-key-upload_card {
  padding: 18px 18px 14px !important;
  border: 1px solid var(--sb-line) !important;
  border-radius: 14px !important;
  background: var(--sb-surface) !important;
}
.st-key-upload_shell,
.st-key-quiz_shell { max-width: 920px; }
[class*="st-key-question_"] {
  margin-bottom: 10px !important;
  padding: 16px 16px 8px !important;
  border: 1px solid var(--sb-line) !important;
  border-radius: 12px !important;
  background: var(--sb-surface) !important;
}
[data-testid="stForm"] {
  padding: 0 !important;
  border: 0 !important;
  background: transparent !important;
}

[data-testid="stAlert"] {
  border: 1px solid var(--sb-line) !important;
  border-radius: 10px !important;
  background: var(--sb-surface) !important;
  color: var(--sb-ink) !important;
  box-shadow: none !important;
}
[data-testid="stAlert"] p { color: var(--sb-ink) !important; font-size: 13px !important; }
[data-testid="stAlert"] svg { color: var(--sb-accent-text) !important; }

[data-testid="stProgress"] > div { background: var(--sb-line) !important; }
[data-testid="stProgress"] > div > div { background: var(--sb-accent) !important; }
[data-testid="stProgress"] p { color: var(--sb-muted) !important; font-size: 11.5px !important; }

/* ---------- quiz / results ---------- */

.app-qmeta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.app-qtitle {
  margin: 8px 0 12px !important;
  font-family: var(--sb-display) !important;
  font-size: clamp(1.1rem, 1.8vw, 1.35rem) !important;
  font-weight: 600 !important;
  line-height: 1.32 !important;
  letter-spacing: -0.02em !important;
  color: var(--sb-ink) !important;
}

.app-score {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  margin: 6px 0 26px;
  padding: 22px 26px;
  border-radius: 14px;
  background: var(--sb-ink);
  color: var(--sb-bg);
}
.app-score-copy { display: flex; flex-direction: column; gap: 5px; }
.app-score-label {
  color: #AEB5C0;
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.app-score-note { color: #D6D2CA; font-size: 13px; }
.app-score-value {
  color: var(--sb-bg);
  font-family: var(--sb-display);
  font-size: clamp(2.6rem, 5vw, 3.6rem);
  font-weight: 500;
  letter-spacing: -0.05em;
  line-height: 0.9;
  white-space: nowrap;
}
.app-score-value small { color: #AEB5C0; font-size: 0.48em; letter-spacing: -0.03em; }

.app-result {
  padding: 20px 0 18px;
  border-top: 1px solid var(--sb-line);
}
.app-result-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}
.app-result-status {
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.app-result.is-correct .app-result-status { color: var(--sb-sage); }
.app-result.is-wrong .app-result-status { color: var(--sb-accent-text); }
.app-result-num {
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 9px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.app-result-q {
  margin: 8px 0 8px !important;
  color: var(--sb-ink) !important;
  font-size: 15.5px;
  font-weight: 500;
  line-height: 1.5;
}
.app-result-answer,
.app-result-exp {
  margin-top: 6px !important;
  color: var(--sb-muted) !important;
  font-size: 13px;
  line-height: 1.65;
}
.app-result-answer strong { color: var(--sb-ink); font-weight: 600; }
.app-source {
  margin-top: 12px;
  padding-left: 12px;
  border-left: 2px solid var(--sb-accent);
}
.app-source.is-unverified { border-left-color: var(--sb-line-strong); }
.app-source span {
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 8.5px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.app-source p {
  margin: 4px 0 0 !important;
  color: var(--sb-muted) !important;
  font-size: 12.5px;
  line-height: 1.6;
}

/* ---------- footer ---------- */

.app-footer {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 8px 24px;
  margin-top: 54px;
  padding-top: 22px;
  border-top: 1px solid var(--sb-line);
}
.app-footer-brand {
  color: var(--sb-ink);
  font-family: var(--sb-display);
  font-size: 16px;
  font-weight: 600;
  letter-spacing: -0.02em;
}
.app-footer-note {
  grid-column: 1;
  color: var(--sb-muted);
  font-size: 11.5px;
  line-height: 1.5;
}
.app-footer-links {
  grid-column: 2;
  grid-row: 1 / span 2;
  display: flex;
  align-items: center;
  gap: 20px;
  font-size: 12px;
}
.app-footer-links a {
  color: var(--sb-ink) !important;
  text-decoration: none !important;
  border-bottom: 1px solid var(--sb-line-strong);
  padding-bottom: 2px;
}
.app-footer-links a:hover { border-color: var(--sb-ink); }
.app-footer-bottom {
  grid-column: 1 / -1;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--sb-line);
  color: var(--sb-muted);
  font-family: var(--sb-mono);
  font-size: 8.5px;
  letter-spacing: 0.07em;
  text-transform: uppercase;
}

/* ---------- responsive ---------- */

@media (max-width: 800px) {
  [data-testid="stMainBlockContainer"],
  .block-container { padding: 12px 18px 48px !important; }
  .app-topbar { margin-bottom: 26px; padding-bottom: 14px; }
  .app-toplink { display: none; }
  .app-eyebrow { gap: 8px; font-size: 9px; letter-spacing: 0.1em; }
  .app-eyebrow::before { width: 16px; }
  .app-title { max-width: 100%; }
  .app-card { margin-top: 0; }
  .app-section-head h2,
  .app-quiz-title { font-size: clamp(1.8rem, 8vw, 2.5rem) !important; }
  .app-score { padding: 18px 20px; }
  .app-footer { grid-template-columns: 1fr; }
  .app-footer-links { grid-column: 1; grid-row: auto; margin-top: 4px; }
  .app-footer-bottom { margin-top: 8px; }
}

@media (prefers-reduced-motion: reduce) {
  .stApp button { transition: none !important; }
}
"""


@st.cache_data(ttl=15, show_spinner=False)
def probe_ollama(base_url: str) -> list[str]:
    """Возвращает список моделей локальной Ollama или пустой список."""
    try:
        import httpx

        url = base_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        with httpx.Client(timeout=1.2, trust_env=False) as client:
            response = client.get(url + "/api/tags")
        if response.status_code != 200:
            return []
        payload = response.json()
        return [str(item.get("name", "")) for item in payload.get("models", []) if item.get("name")]
    except Exception:
        return []


def pick_model(models: list[str]) -> str:
    if DEFAULT_MODEL in models:
        return DEFAULT_MODEL
    return models[0] if models else DEFAULT_MODEL


def render_topbar(models: list[str]) -> None:
    online = bool(models)
    label = "Локальный ИИ" if online else "Демо-режим"
    chip_class = "is-on" if online else "is-off"
    meta = "Qwen3 · Ollama" if online else "Qwen3 · демо"
    st.markdown(
        f"""
        <div class="app-topbar">
          <div class="app-brand">
            <span class="app-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
                <path d="M12 3.2v17.6M4.6 7.4l14.8 9.2M19.4 7.4 4.6 16.6"/>
                <circle cx="12" cy="12" r="2.1" fill="currentColor" stroke="none"/>
              </svg>
            </span>
            <span>StudyBloom</span>
          </div>
          <div class="app-topmeta">
            <span class="app-chip {chip_class}"><span class="app-dot"></span>{label}</span>
            <span class="app-toplink">{meta}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(models: list[str]) -> None:
    online = bool(models)
    model_name = pick_model(models)
    status = "Ollama на связи" if online else "Ollama не найдена"
    status_class = "is-on" if online else "is-off"
    hint = (
        ""
        if online
        else (
            '<p class="app-card-hint">Запустите Ollama, чтобы включить локальную '
            "генерацию. Демо-режим работает без неё.</p>"
        )
    )

    left, right = st.columns([1.3, 0.7], gap="large")
    with left:
        st.markdown(
            """
            <section class="app-hero">
              <p class="app-eyebrow">Локальная AI-платформа для учёбы</p>
              <h1 class="app-title">Умные тесты<br>по вашим <em>материалам</em>.</h1>
              <p class="app-lead">
                Загрузите лекцию или конспект — Qwen3 найдёт главное и соберёт
                тест с цитатами из источника. Всё считается на вашем компьютере.
              </p>
              <div class="app-actions">
                <span class="app-meta">PDF · DOCX · до 10 млн символов · локально</span>
              </div>
            </section>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <aside class="app-card">
              <p class="app-card-label">Локальный контур</p>
              <div class="app-spec"><span>Модель</span><strong>{html.escape(model_name)}</strong></div>
              <div class="app-spec"><span>Обработка</span><strong>на устройстве</strong></div>
              <div class="app-spec"><span>Форматы</span><strong>PDF · DOCX</strong></div>
              <div class="app-spec"><span>Лимит</span><strong>10 млн символов</strong></div>
              <div class="app-status {status_class}"><span class="app-dot"></span>{status}</div>
              {hint}
            </aside>
            """,
            unsafe_allow_html=True,
        )


def render_upload(models: list[str]) -> None:
    st.markdown('<div id="upload" style="scroll-margin-top: 24px;"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="app-section-head">
          <p class="app-eyebrow"><span class="app-eyebrow-num">01</span> Материалы</p>
          <h2>Загрузите лекцию</h2>
          <p>PDF или DOCX либо текст. StudyBloom разобьёт материал на фрагменты
          и соберёт вопросы с опорой на источник.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    default_mode_index = 0 if models else 1
    default_model = pick_model(models)

    mode_col, model_col = st.columns([1.15, 0.85], gap="medium")
    with mode_col:
        mode_label = st.selectbox(
            "Режим",
            list(MODES),
            index=default_mode_index,
            help="Локальный режим обращается к Ollama на этом компьютере.",
        )
    with model_col:
        model = st.text_input(
            "Модель Ollama",
            value=default_model,
            disabled=(mode_label == DEMO_MODE),
            help="Например, qwen3:8b.",
        )

    if mode_label == DEMO_MODE:
        st.caption("Демо-режим вернёт пример теста и не анализирует загруженный файл.")
    else:
        st.caption("Qwen3 работает на этом компьютере; генерация может занять несколько минут.")

    with st.container(border=True, key="upload_card"):
        with st.form("upload_form"):
            uploaded_file = st.file_uploader("Файл лекции · PDF или DOCX")
            with st.expander("Не получается загрузить файл? Указать путь"):
                local_path = st.text_input(
                    "Полный путь к PDF или DOCX",
                    placeholder=r"C:\Users\...\lecture.docx",
                )
                st.caption("Работает при локальном запуске приложения.")
            pasted_text = st.text_area(
                "Или вставьте текст",
                height=120,
                placeholder="Конспект, глава учебника или заметки…",
            )
            count_col, diff_col = st.columns(2)
            with count_col:
                question_count = st.number_input("Количество вопросов", min_value=3, max_value=15, value=5)
            with diff_col:
                difficulty = st.selectbox("Сложность", ["Лёгкая", "Средняя", "Сложная"], index=1)

            generate = st.form_submit_button(
                "Сгенерировать тест",
                type="primary",
                use_container_width=True,
            )

    if generate:
        handle_generate(
            uploaded_file=uploaded_file,
            local_path=local_path,
            pasted_text=pasted_text,
            question_count=int(question_count),
            difficulty=difficulty,
            mode_label=mode_label,
            model=model,
        )


def handle_generate(
    uploaded_file: Any,
    local_path: str,
    pasted_text: str,
    question_count: int,
    difficulty: str,
    mode_label: str,
    model: str,
) -> None:
    material = ""
    if uploaded_file is None and local_path and local_path.strip():
        candidate = Path(local_path.strip().strip('"').strip("'")).expanduser()
        if not candidate.is_file():
            st.error(f"Файл не найден: {candidate}")
            return
        try:
            uploaded_file = _LocalFile(candidate.name, candidate.read_bytes())
        except Exception as exc:
            st.error(f"Не удалось прочитать файл по пути: {exc}")
            return

    if uploaded_file is not None:
        try:
            material = extract_uploaded_material(uploaded_file)
        except Exception as exc:
            st.error(f"Не удалось прочитать файл: {exc}")
            return

    if pasted_text and pasted_text.strip():
        material = (material + "\n\n" + pasted_text).strip()

    if not material:
        st.error("Добавьте файл лекции или вставьте текст.")
        return

    if len(material) > MAX_MATERIAL_LENGTH:
        st.error(
            f"Материал больше {MAX_MATERIAL_LENGTH:,} символов. "
            "Загрузите файл меньшего размера."
        )
        return

    if mode_label == DEMO_MODE:
        set_quiz(DEMO_QUIZ, difficulty)
        return

    progress = st.progress(0, text="Готовлю материал…")

    def update_progress(done: int, total: int) -> None:
        ratio = (done / total) if total else 0.0
        progress.progress(
            min(ratio, 1.0),
            text=f"Анализирую фрагмент {min(done + 1, total)} из {total}…",
        )

    try:
        quiz = generate_quiz_from_large_material(
            material,
            question_count,
            difficulty,
            model,
            DEFAULT_OLLAMA_URL,
            progress_callback=update_progress,
        )
        progress.progress(1.0, text="Готово")
        set_quiz(quiz, difficulty)
    except Exception as exc:
        progress.empty()
        st.error(f"Не удалось создать тест: {exc}")


def set_quiz(quiz: dict[str, Any], difficulty: str) -> None:
    clear_answers()
    st.session_state["quiz"] = quiz
    st.session_state["quiz_meta"] = {"difficulty": difficulty}
    st.session_state["quiz_nonce"] = str(time.time_ns())
    st.session_state.pop("quiz_result", None)
    st.rerun()


def clear_answers() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("q_"):
            del st.session_state[key]
    st.session_state.pop("quiz_result", None)


def reset_quiz() -> None:
    clear_answers()
    for key in ("quiz", "quiz_meta", "quiz_nonce"):
        st.session_state.pop(key, None)
    st.rerun()


def render_quiz(quiz: dict[str, Any], meta: dict[str, Any]) -> None:
    questions = quiz.get("questions", [])
    total = len(questions)
    title = str(quiz.get("title") or "Учебный тест")
    difficulty = str(meta.get("difficulty", "")).strip()
    question_word = "вопрос" if total == 1 else ("вопроса" if 2 <= total <= 4 else "вопросов")
    meta_line = f"{total} {question_word}"
    if difficulty:
        meta_line += f" · {difficulty.lower()} сложность"

    st.markdown(
        f"""
        <div class="app-quiz-head">
          <p class="app-eyebrow"><span class="app-eyebrow-num">02</span> Проверка знаний</p>
          <h1 class="app-quiz-title">{html.escape(title)}</h1>
          <p class="app-quiz-meta">{html.escape(meta_line)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_col, reset_col = st.columns([0.64, 0.36], gap="small")
    with action_col:
        st.download_button(
            "Скачать тест в JSON",
            data=json.dumps(quiz, ensure_ascii=False, indent=2),
            file_name="studybloom_test.json",
            mime="application/json",
            use_container_width=True,
        )
    with reset_col:
        if st.button("Новый тест", type="secondary", use_container_width=True):
            reset_quiz()

    notice = str(quiz.get("notice") or "").strip()
    if notice:
        st.markdown(f'<div class="app-notice">{html.escape(notice)}</div>', unsafe_allow_html=True)

    nonce = str(st.session_state.get("quiz_nonce", "0"))
    answers: list[str | None] = []

    with st.form("quiz_form"):
        for index, question in enumerate(questions):
            with st.container(border=True, key=f"question_{index}"):
                st.markdown(
                    f"""
                    <div class="app-qmeta"><span>Вопрос {index + 1:02d}</span><span>4 варианта</span></div>
                    <h3 class="app-qtitle">{html.escape(str(question.get("question", "")))}</h3>
                    """,
                    unsafe_allow_html=True,
                )
                answer = st.radio(
                    "Выберите ответ",
                    question.get("options", []),
                    index=None,
                    key=f"q_{nonce}_{index}",
                    label_visibility="collapsed",
                )
                answers.append(answer)

        submitted = st.form_submit_button(
            "Проверить результаты",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if any(answer is None for answer in answers):
            st.warning("Ответьте на все вопросы, чтобы увидеть результат.")
        else:
            st.session_state["quiz_result"] = {"answers": answers}

    result = st.session_state.get("quiz_result")
    if result and len(result.get("answers", [])) == total:
        render_results(quiz, result["answers"])
        if st.button("Пройти заново", type="secondary", use_container_width=True):
            clear_answers()
            st.rerun()


def render_results(quiz: dict[str, Any], answers: list[str | None]) -> None:
    questions = quiz.get("questions", [])
    total = len(questions)
    score = 0

    for index, question in enumerate(questions):
        options = question.get("options", [])
        correct_index = int(question.get("correct_index", 0))
        correct_option = options[correct_index] if 0 <= correct_index < len(options) else ""
        if index < len(answers) and answers[index] == correct_option:
            score += 1

    st.markdown(
        f"""
        <div class="app-score">
          <div class="app-score-copy">
            <span class="app-score-label">Результат</span>
            <span class="app-score-note">Верных ответов</span>
          </div>
          <div class="app-score-value">{score} <small>/ {total}</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for index, question in enumerate(questions):
        options = question.get("options", [])
        correct_index = int(question.get("correct_index", 0))
        correct_option = options[correct_index] if 0 <= correct_index < len(options) else ""
        is_correct = index < len(answers) and answers[index] == correct_option
        result_class = "is-correct" if is_correct else "is-wrong"
        status = "Верно" if is_correct else "Неверно"

        answer_html = ""
        if not is_correct:
            answer_html = (
                '<p class="app-result-answer">Правильный ответ: '
                f"<strong>{html.escape(str(correct_option))}</strong></p>"
            )

        explanation = str(question.get("explanation", "")).strip()
        explanation_html = (
            f'<p class="app-result-exp">{html.escape(explanation)}</p>' if explanation else ""
        )

        excerpt = str(question.get("source_excerpt", "")).strip()
        source_html = ""
        if excerpt:
            verified = bool(question.get("is_verified", True))
            source_class = "app-source" + ("" if verified else " is-unverified")
            source_label = "Фрагмент источника" if verified else "Фрагмент источника · требует проверки"
            source_html = (
                f'<div class="{source_class}"><span>{source_label}</span>'
                f"<p>«{html.escape(excerpt)}»</p></div>"
            )

        st.markdown(
            f"""
            <article class="app-result {result_class}">
              <div class="app-result-top">
                <span class="app-result-status">{status}</span>
                <span class="app-result-num">Вопрос {index + 1:02d}</span>
              </div>
              <p class="app-result-q">{html.escape(str(question.get("question", "")))}</p>
              {answer_html}
              {explanation_html}
              {source_html}
            </article>
            """,
            unsafe_allow_html=True,
        )


def render_footer() -> None:
    year = time.strftime("%Y")
    st.markdown(
        f"""
        <footer class="app-footer">
          <div class="app-footer-brand">StudyBloom</div>
          <p class="app-footer-note">Умные тесты по вашим материалам. Данные остаются у вас.</p>
          <div class="app-footer-links">
            <a href="mailto:hello@studybloom.app">hello@studybloom.app</a>
            <a href="https://github.com/t28frgzdjd-collab/StudyBloom_Cloud" target="_blank" rel="noopener noreferrer">GitHub</a>
          </div>
          <div class="app-footer-bottom">© {year} StudyBloom · Qwen3 · Streamlit</div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="StudyBloom — умные тесты",
        page_icon="✳️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown("<style>" + APP_CSS + "</style>", unsafe_allow_html=True)

    models = probe_ollama(DEFAULT_OLLAMA_URL)

    render_topbar(models)

    quiz = st.session_state.get("quiz")
    if quiz:
        with st.container(key="quiz_shell"):
            render_quiz(quiz, st.session_state.get("quiz_meta", {}))
    else:
        render_hero(models)
        with st.container(key="upload_shell"):
            render_upload(models)

    render_footer()


if __name__ == "__main__":
    main()
