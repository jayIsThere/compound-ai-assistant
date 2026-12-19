from pathlib import Path
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NOTES_DIR = Path("notes")
OLLAMA_URL = "http://localhost:11434/api/generate"


def load_notes() -> list[dict]:
    docs = []
    for path in sorted(NOTES_DIR.glob("*.txt")):
        docs.append({"filename": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


def retrieve_notes(query: str, top_k: int = 3) -> list[dict]:
    docs = load_notes()
    if not docs:
        return []

    corpus = [d["text"] for d in docs] + [query]
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()

    ranked_idx = scores.argsort()[::-1]
    selected = [
        {"filename": docs[i]["filename"], "text": docs[i]["text"], "score": float(scores[i])}
        for i in ranked_idx[:top_k]
        if scores[i] > 0.0
    ]

    if not selected:
        selected = [
            {"filename": docs[i]["filename"], "text": docs[i]["text"], "score": float(scores[i])}
            for i in ranked_idx[:2]
        ]
    return selected


def call_ollama(prompt: str, model: str = "qwen2.5:3b") -> str:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=90,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return (
            "Ollama ist lokal nicht erreichbar (http://localhost:11434). "
            "Bitte starte Ollama (z. B. `ollama serve`) und stelle sicher, "
            f"dass das Modell `{model}` geladen ist."
        )
    except Exception as exc:
        return f"Fehler beim lokalen LLM-Aufruf: {exc}"


def answer_question(question: str, model: str = "qwen2.5:3b") -> tuple[str, list[dict]]:
    relevant = retrieve_notes(question, top_k=3)
    context = "\n\n".join(f"[{d['filename']}]\n{d['text']}" for d in relevant)
    prompt = (
        "Du bist ein sachlicher Assistent für Kunststoff-Materialentwicklung (Compounding).\n"
        "Beantworte die Frage präzise auf Deutsch und stütze dich ausschließlich auf die "
        "folgenden internen Labornotizen. Nenne dabei die jeweilige Versuchsnummer.\n\n"
        f"Labornotizen:\n{context}\n\n"
        f"Frage: {question}\n"
        "Antwort:"
    )
    return call_ollama(prompt, model=model), relevant


def generate_summary(recipe: dict, pred_zug: float, pred_impact: float, model: str = "qwen2.5:3b") -> tuple[str, list[dict]]:
    query = (
        f"Glasfaser {recipe['glasfaser_pct']} Rezyklat {recipe['rezyklat_pct']} "
        f"Schlagzähmodifikator {recipe['modifier_pct']} Haftvermittler {recipe['additiv_pct']} "
        f"Extrusionstemperatur {recipe['temp_c']}"
    )
    relevant = retrieve_notes(query, top_k=3)
    context = "\n\n".join(f"[{d['filename']}]\n{d['text']}" for d in relevant)

    prompt = (
        "Du bist ein sachlicher Assistent für Materialentwicklung.\n"
        "Erstelle eine kurze technische Vorab-Bewertung (max. 5 Sätze, auf Deutsch) "
        "für folgende geplante PP-Rezeptur anhand der ML-Prognose und der Labornotizen. "
        "Weise auf mögliche Prozessrisiken oder Optimierungshebel hin.\n\n"
        f"Rezeptur: Glasfaser {recipe['glasfaser_pct']}%, Rezyklat-PP {recipe['rezyklat_pct']}%, "
        f"Schlagzähmodifikator {recipe['modifier_pct']}%, Additiv/Haftvermittler {recipe['additiv_pct']}%, "
        f"PP-Neuware {recipe['pp_neuware_pct']}%, Extrusionstemperatur {recipe['temp_c']} °C.\n"
        f"ML-Prognose: Zugfestigkeit {pred_zug:.1f} MPa, Kerbschlagzähigkeit {pred_impact:.1f} kJ/m².\n\n"
        f"Relevante Labornotizen:\n{context}\n\n"
        "Kurzbewertung:"
    )
    return call_ollama(prompt, model=model), relevant
