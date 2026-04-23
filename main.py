from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
import spacy
import uuid
import json
import os
from io import BytesIO
import requests
from spacy.lang.en.stop_words import STOP_WORDS
from fastapi.middleware.cors import CORSMiddleware

from docx import Document
from PyPDF2 import PdfReader
from pptx import Presentation
from fastapi.staticfiles import StaticFiles

app = FastAPI()

# Load NLP model
nlp = spacy.load("en_core_web_sm")

DICT_FILE = "word_dict.json"
BOOK_FOLDER = "book_outputs"

os.makedirs(BOOK_FOLDER, exist_ok=True)

word_dict = {}
word_counter = 1

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.mount("/files", StaticFiles(directory="book_outputs"), name="files")

# ---------------------------
# LOAD & SAVE DICTIONARY
# ---------------------------
def load_dict():
    global word_dict, word_counter

    if os.path.exists(DICT_FILE):
        with open(DICT_FILE, "r") as f:
            try:
                word_dict = json.load(f)
            except:
                word_dict = {}

        word_counter = max(word_dict.values()) + 1 if word_dict else 1
    else:
        word_dict = {}
        word_counter = 1


def save_dict():
    with open(DICT_FILE, "w") as f:
        json.dump(word_dict, f, indent=4)


load_dict()


# ---------------------------
# WORD → ID
# ---------------------------
def get_word_id(word):
    global word_counter
    word = word.lower()

    if word not in word_dict:
        word_dict[word] = word_counter
        word_counter += 1

    return word_dict[word]


# ---------------------------
# CORE PROCESS
# ---------------------------
def process_text(title, author, document):

    book_id = str(uuid.uuid4())
    doc = nlp(document)

    results = []
    sentence_id = 1

    for sent in doc.sents:
        nouns = []
        modifiers = {}

        for token in sent:

            if (
                token.pos_ in ["NOUN", "PROPN"]
                or token.tag_ in ["NN", "NNS", "VBG"]
            ) and token.is_alpha and len(token.text) > 2:

                noun_word = token.lemma_.lower()
                noun_id = get_word_id(noun_word)

                nouns.append(noun_id)
                modifiers[noun_id] = []

                # 🔥 Attach modifiers to THIS noun
                for child in token.children:

                    if child.dep_ in ["amod", "compound", "nummod"]:

                        mod_word = child.lemma_.lower()
                        mod_id = get_word_id(mod_word)

                        if mod_id not in modifiers[noun_id]:
                            modifiers[noun_id].append(mod_id)

        # 🔥 Remove empty modifier entries (optional but recommended)
        modifiers = {k: v for k, v in modifiers.items() if v}

        if nouns:
            results.append({
                "sentence_id": sentence_id,
                "text": sent.text.strip(),
                "nouns": nouns,
                "modifiers": modifiers
            })
            sentence_id += 1

    save_dict()

    output = {
        "book_id": book_id,
        "title": title,
        "author": author,
        "sentences": results
    }

    with open(os.path.join(BOOK_FOLDER, f"{book_id}.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    return output


# ---------------------------
# CLEAN QUERY
# ---------------------------
def clean_and_extract(query):
    doc = nlp(query)

    nouns = []
    modifiers_map = {}

    for token in doc:

        if token.text.lower() in STOP_WORDS:
            continue

        if (
            token.pos_ in ["NOUN", "PROPN"]
            or token.tag_ in ["NN", "NNS", "VBG"]
        ):

            noun = token.lemma_.lower()
            nouns.append(noun)
            modifiers_map[noun] = []

            for child in token.children:
                if child.dep_ in ["amod", "compound"]:
                    mod = child.lemma_.lower()

                    if mod not in modifiers_map[noun]:
                        modifiers_map[noun].append(mod)

    return nouns, modifiers_map

# ---------------------------
# 🔥 FIXED LLM FUNCTION
# ---------------------------
def expand_with_llm(query):

    prompt = f"""
You are an NLP system.

TASK:
1. Extract nouns
2. Extract modifiers (adjectives or compound words)
3. Provide 2 synonyms for each

STRICT:
Return ONLY JSON

FORMAT:
{{
  "nouns": [],
  "modifiers": [],
  "synonyms": {{
    "word": ["syn1", "syn2"]
  }}
}}

Query: {query}
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi3",
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0}
            },
            timeout=5   # 🔥 prevent hanging
        )

        output = response.json().get("response", "")

        # 🔥 Extract JSON safely
        start = output.find("{")
        end = output.rfind("}") + 1
        clean_json = output[start:end]

        return json.loads(clean_json)

    except Exception as e:
        print("LLM ERROR:", e)
        return {"nouns": [], "modifiers": [], "synonyms": {}}


# ---------------------------
# WORD → IDS
# ---------------------------
def words_to_ids(words, synonyms_map):
    ids = set()
    matched = []

    for word in words:
        if word in word_dict:
            ids.add(word_dict[word])
            matched.append(word)

        if word in synonyms_map:
            for syn in synonyms_map[word]:
                syn = syn.lower()
                if syn in word_dict:
                    ids.add(word_dict[syn])
                    matched.append(syn)

    return list(ids), matched


# ---------------------------
# MATCHING
# ---------------------------
def match_and_rank(query_noun_ids, query_mod_ids):

    results = []

    for file in os.listdir(BOOK_FOLDER):

        if not file.endswith(".json"):   # 🔥 FIX
            continue

        with open(os.path.join(BOOK_FOLDER, file), "r", encoding="utf-8") as f:
            book = json.load(f)

        for sent in book["sentences"]:

            noun_match = len(set(sent["nouns"]) & set(query_noun_ids))

            mod_match = 0
            for mods in sent["modifiers"].values():
                mod_match += len(set(mods) & set(query_mod_ids))

            score = (noun_match * 3) + mod_match

            if score > 0:
                results.append({
                    "book": book["title"],
                    "sentence": sent["text"],
                    "score": score
                })

    return sorted(results, key=lambda x: x["score"], reverse=True)


# ---------------------------
# FILE EXTRACTION
# ---------------------------
def extract_text_from_docx(file):
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs])


def extract_text_from_pdf(file):
    reader = PdfReader(file)
    return "".join([page.extract_text() or "" for page in reader.pages])


def extract_text_from_pptx(file):
    prs = Presentation(file)
    text = ""
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"
    return text
# ---------------------------
# ID → WORD
# ---------------------------
def get_word_from_id(word_id):
    for word, wid in word_dict.items():
        if wid == word_id:
            return word
    return None
# ---------------------------
# GRAPH → READABLE
# ---------------------------
def convert_graph(sentence):

    noun_words = [get_word_from_id(n) for n in sentence["nouns"]]

    modifier_map = {}

    for noun_id, mods in sentence["modifiers"].items():
        noun_word = get_word_from_id(int(noun_id))
        modifier_map[noun_word] = [get_word_from_id(m) for m in mods]

    return {
        "sentence_id": sentence["sentence_id"],
        "text": sentence["text"],
        "nouns": noun_words,
        "modifiers": modifier_map
    }
def match_and_rank_full(query_noun_ids, query_mod_ids):

    results = []

    for file in os.listdir(BOOK_FOLDER):

        if not file.endswith(".json"):
            continue

        with open(os.path.join(BOOK_FOLDER, file), "r", encoding="utf-8") as f:
            book = json.load(f)

        for sent in book["sentences"]:

            noun_match = len(set(sent["nouns"]) & set(query_noun_ids))

            mod_match = 0
            for mods in sent["modifiers"].values():
                mod_match += len(set(mods) & set(query_mod_ids))

            score = (noun_match * 5) + (mod_match * 2)

            if score > 0:
                results.append({
                    "book": book["title"],
                    "author": book["author"],
                    "sentence": sent,
                    "score": score
                })

    return sorted(results, key=lambda x: x["score"], reverse=True)
# ---------------------------
# GIST GENERATION (LLM)
# ---------------------------
def generate_gist(query, findings):

    if not findings:
        return "No relevant information found."

    # take top 3 sentences only
    context = "\n".join([f["graph"]["text"] for f in findings[:3]])

    prompt = f"""
You are a helpful assistant.

A system retrieved the following information for the query:

Query: "{query}"

Information:
{context}

Task:
Explain the answer in simple human language.

Rules:
- Do NOT mention "system"
- Do NOT copy sentences
- Explain like a teacher
- 2-3 lines only
- Be natural and clear

Answer:
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi3",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.5   # 🔥 more natural
                }
            },
            timeout=6
        )

        output = response.json().get("response", "").strip()

        # ✅ check valid output
        if output and len(output) > 20:
            return output

        raise ValueError("Weak response")

    except Exception as e:
        print("GIST ERROR:", e)

        # 🔥 smarter fallback (not hardcoded generic)
        key_sent = findings[0]["graph"]["text"]
        return key_sent[:200]



# ---------------------------
# APIs
# ---------------------------
class BookInput(BaseModel):
    title: str
    author: str
    document: str


@app.post("/process-book")
def process_book(book: BookInput):
    return process_text(book.title, book.author, book.document)


@app.post("/upload-book")
async def upload_book(
    title: str = Form(...),
    author: str = Form(...),
    file: UploadFile = File(...)
):
    content = await file.read()
    name = file.filename.lower()

    book_id = str(uuid.uuid4())

    # ✅ SAVE ORIGINAL FILE (IMPORTANT)
    file_extension = name.split(".")[-1]
    file_path = os.path.join(BOOK_FOLDER, f"{book_id}.{file_extension}")

    with open(file_path, "wb") as f:
        f.write(content)

    # Extract text
    if name.endswith(".txt"):
        text = content.decode("utf-8")
    elif name.endswith(".docx"):
        text = extract_text_from_docx(BytesIO(content))
    elif name.endswith(".pdf"):
        text = extract_text_from_pdf(BytesIO(content))
    elif name.endswith(".pptx"):
        text = extract_text_from_pptx(BytesIO(content))
    else:
        return {"error": "Unsupported file"}

    # Process text
    output = process_text(title, author, text)

    # ✅ RETURN FILE URL
    return {
        "book_id": book_id,
        "file_url": f"http://127.0.0.1:8000/files/{book_id}.{file_extension}"
    }


class QueryInput(BaseModel):
    query: str


@app.post("/query")
def query_api(data: QueryInput):

    nouns, modifiers_map = clean_and_extract(data.query)

    # flatten modifiers
    flat_modifiers = []
    for mods in modifiers_map.values():
        flat_modifiers.extend(mods)

    llm_data = expand_with_llm(data.query)
    synonyms = llm_data.get("synonyms", {})

    noun_ids, matched_nouns = words_to_ids(nouns, synonyms)
    mod_ids, matched_mods = words_to_ids(flat_modifiers, synonyms)

    results = match_and_rank(noun_ids, mod_ids)

    return {
        "query": data.query,
        "matched_nouns": matched_nouns,
        "matched_modifiers": matched_mods,
        "top_results": results[:10]
    }
# ---------------------------
# FINAL RESPONSE API
# ---------------------------
@app.post("/query-response")
def query_response(data: QueryInput):

    nouns, modifiers_map = clean_and_extract(data.query)

    flat_modifiers = []
    for mods in modifiers_map.values():
        flat_modifiers.extend(mods)

    llm_data = expand_with_llm(data.query)
    synonyms = llm_data.get("synonyms", {})

    noun_ids, _ = words_to_ids(nouns, synonyms)
    mod_ids, _ = words_to_ids(flat_modifiers, synonyms)

    results = match_and_rank_full(noun_ids, mod_ids)
    top = results[:5]

    findings = []

    for r in top:
        readable_graph = convert_graph(r["sentence"])

        findings.append({
            "book": r["book"],
            "author": r["author"],
            "score": r["score"],
            "graph": readable_graph
        })

    # 🔥 NEW HUMAN-LIKE GIST
    gist = generate_gist(data.query, findings)

    return {
        "query": data.query,
        "gist": gist,
        "findings": findings
    }