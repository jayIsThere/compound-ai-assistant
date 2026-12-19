# Compound-AI Assistant (PoC)

Ein kleiner lokaler Prototyp für die Arbeit mit Kunststoff-Rezepturen (PP-basiert). Die Idee dahinter: Bevor man im Labor neue Mischungen testet, schätzt ein ML-Modell grob ab, wie sich Zugfestigkeit und Kerbschlagzähigkeit verändern. Zusätzlich gibt es einen lokalen Assistenten, der alte Labornotizen durchsucht und Fragen dazu beantwortet.

Da Rezepturen und Versuchsdaten in der Praxis vertraulich sind, läuft alles **komplett lokal auf dem eigenen Rechner** – ohne Cloud-APIs.

---

## Was die App kann

* **Werte vorhersagen (XGBoost):** Man stellt über Schieberegler die Anteile (Glasfaser, Rezyklat-PP, Schlagzähmodifikator, Additiv) und die Temperatur ein. Das Modell schätzt daraus Zugfestigkeit (MPa) und Kerbschlagzähigkeit (kJ/m²) und vergleicht sie direkt mit den gewünschten Mindestwerten.
* **Verstehen, warum der Wert so ist (SHAP):** Statt nur eine Zahl auszugeben, zeigt ein Balkendiagramm für jede Zutat an, ob sie den Wert im Vergleich zum Durchschnitt nach oben (grün) oder nach unten (rot) zieht. So sieht man direkt den Zielkonflikt zwischen Steifigkeit (z. B. durch Glasfaser) und Zähigkeit (z. B. durch Schlagzähmodifikator).
* **Labornotizen durchsuchen (lokales RAG mit Ollama):** Unten in der App kann man Fragen zu früheren Versuchen stellen oder eine kurze Einschätzung zur aktuellen Mischung erstellen lassen. Das Skript sucht per TF-IDF die passendsten Textdateien aus `notes/` heraus und gibt sie an ein lokales LLM (`qwen2.5:3b` über Ollama) weiter. Die genutzten Originalnotizen werden mit angezeigt, damit man die Antwort direkt prüfen kann.

---

## Aufbau des Projekts

```text
generate_data.py  ──▶  data/compounds.csv & notes/*.txt
                            │
train_model.py    ◀─────────┘  (80 % Training / 20 % Test, XGBoost)
       │
       ▼
data/compound_models.joblib
       │
app.py (Streamlit)  ◀──  rag_local.py (TF-IDF-Suche + Ollama)
```

* `generate_data.py`: Erstellt 500 künstliche Rezepturen (inklusive ein paar nichtlinearer Effekte, z. B. Materialabbau bei zu hoher Temperatur und viel Rezyklat) sowie 6 kurze Beispiel-Notizen als `.txt`.
* `train_model.py`: Trainiert zwei getrennte `XGBRegressor`-Modelle (400 Zeilen zum Lernen, 100 zum Testen), berechnet $R^2$ und MAE und speichert alles als `.joblib`-Datei.
* `rag_local.py`: Liest die `.txt`-Dateien ein, sucht per `TfidfVectorizer` nach ähnlichen Einträgen und schickt den Prompt lokal per HTTP an Ollama.
* `app.py`: Die Weboberfläche mit Streamlit. Modelle und SHAP-Explainer werden über `@st.cache_resource` zwischengespeichert, damit die App beim Schieben der Regler nicht ständig neu lädt.

---

## Verwendete Tools

* **ML & Erklärung:** Python, XGBoost, scikit-learn, SHAP, Pandas, NumPy, Matplotlib
* **Lokales LLM & Suche:** Ollama (`qwen2.5:3b`), TF-IDF (`scikit-learn`), Requests
* **Oberfläche:** Streamlit

<img width="1463" height="811" alt="스크린샷 2026-12-19 21-47-04" src="https://github.com/user-attachments/assets/715819e7-16ac-41c2-b269-dfbb9ee39308" />
<img width="1459" height="388" alt="image" src="https://github.com/user-attachments/assets/8c3ff8da-24b9-4aca-a605-ea269a343ba3" />



---

## Lokal ausführen

Du brauchst **Python 3.10+** und ein lokal laufendes **[Ollama](https://ollama.com/)**.

```bash
# 1. Repo klonen und Pakete installieren
git clone git@github.com:<DEIN-USERNAME>/compound-ai-assistant.git
cd compound-ai-assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Beispieldaten erzeugen und Modelle trainieren
python generate_data.py
python train_model.py

# 3. Lokales Sprachmodell laden und App starten
ollama pull qwen2.5:3b
streamlit run app.py
```

---

## Was hier noch fehlt (Grenzen des Prototyps)

Das Ganze ist bewusst einfach gehalten, um den Ablauf einmal komplett lokal durchzuspielen:

* **Keine echten Messdaten:** Die Daten sind selbst generiert und folgen vereinfachten Regeln. Deshalb liegt der $R^2$-Wert bei unrealistisch sauberen ~0,97. Mit echten Labordaten (Messrauschen, Chargenschwankungen) müsste man deutlich mehr Zeit in Datenbereinigung und Tuning stecken.
* **Einfache Suche (TF-IDF):** Für 6 kurze Notizen reicht eine Stichwortsuche völlig aus. Wenn später Hunderte PDFs oder unterschiedlich formulierte Berichte dazukommen, sollte man den Suchteil durch Embeddings und eine lokale Vektordatenbank (z. B. Chroma oder FAISS) ersetzen.
* **Kleines Sprachmodell:** Damit das Modell auch auf einer normalen Laptop-CPU läuft, nutze ich `qwen2.5:3b`. Auf Deutsch schleichen sich dabei manchmal kleine Tipp- oder Grammatikfehler ein. Mit einer GPU ließe sich problemlos ein größeres Modell einsetzen.
* **Streamlit als UI:** Zum schnellen Testen ideal – für eine echte interne Anwendung im Betrieb würde man Backend (z. B. FastAPI) und Frontend sauber trennen.
