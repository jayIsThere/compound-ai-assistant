from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from rag_local import answer_question, generate_summary

st.set_page_config(page_title="Compound-AI Assistant", layout="wide")

FEATURE_LABELS = {
    "glasfaser_pct": "Glasfaser (%)",
    "rezyklat_pct": "Rezyklat-PP (%)",
    "modifier_pct": "Schlagzähmodifikator (%)",
    "additiv_pct": "Additiv / Haftvermittler (%)",
    "pp_neuware_pct": "PP-Neuware (%)",
    "temp_c": "Extrusionstemperatur (°C)",
}


@st.cache_resource
def load_bundle():
    bundle = joblib.load(Path("data/compound_models.joblib"))
    explainers = {
        target: shap.TreeExplainer(model)
        for target, model in bundle["models"].items()
    }
    return bundle, explainers


def plot_shap_bar(shap_vals, feature_names, title: str, unit: str):
    labels = [FEATURE_LABELS[f] for f in feature_names]
    order = sorted(range(len(shap_vals)), key=lambda i: abs(shap_vals[i]))
    sorted_vals = [shap_vals[i] for i in order]
    sorted_labels = [labels[i] for i in order]
    colors = ["#2b8a3e" if v >= 0 else "#c92a2a" for v in sorted_vals]

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.barh(sorted_labels, sorted_vals, color=colors)
    ax.axvline(0, color="#495057", linewidth=0.9)
    ax.set_xlabel(f"Einfluss auf Prognose ({unit})")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


bundle, explainers = load_bundle()
models = bundle["models"]
metrics = bundle["metrics"]
features = bundle["features"]

st.title("Compound-AI Assistant (Prototyp)")
st.caption(
    "Kombination aus tabellarischem ML (XGBoost + SHAP) für Eigenschaftsprognosen "
    "und lokalem LLM (Ollama) zur datenschutzkonformen Auswertung interner Labornotizen."
)

# --- Sidebar: 배합비 및 목표치 설정 ---
st.sidebar.header("1. Rezeptur & Prozess")
glasfaser = st.sidebar.slider("Glasfaser (%)", 0.0, 40.0, 20.0, 0.5)
rezyklat = st.sidebar.slider("Rezyklat-PP (%)", 0.0, 40.0, 15.0, 0.5)
modifier = st.sidebar.slider("Schlagzähmodifikator (%)", 0.0, 15.0, 5.0, 0.5)
additiv = st.sidebar.slider("Additiv / Haftvermittler (%)", 1.0, 5.0, 2.5, 0.1)
pp_neuware = round(100.0 - (glasfaser + rezyklat + modifier + additiv), 2)
st.sidebar.info(f"Automatisch berechnet — **PP-Neuware: {pp_neuware:.1f}%**")
temp_c = st.sidebar.slider("Extrusionstemperatur (°C)", 200.0, 240.0, 220.0, 1.0)

st.sidebar.divider()
st.sidebar.header("2. Zielwerte (Kundenanforderung)")
target_zug = st.sidebar.number_input("Min. Zugfestigkeit (MPa)", 20.0, 100.0, 55.0, 1.0)
target_impact = st.sidebar.number_input("Min. Kerbschlagzähigkeit (kJ/m²)", 2.0, 25.0, 9.0, 0.5)

st.sidebar.divider()
ollama_model = st.sidebar.text_input("Lokales Ollama-Modell", value="qwen2.5:3b")

recipe = {
    "glasfaser_pct": glasfaser,
    "rezyklat_pct": rezyklat,
    "modifier_pct": modifier,
    "additiv_pct": additiv,
    "pp_neuware_pct": pp_neuware,
    "temp_c": temp_c,
}
X_input = pd.DataFrame([recipe])[features]

# --- 1. ML 예측 결과 ---
pred_zug = float(models["zugfestigkeit_mpa"].predict(X_input)[0])
pred_impact = float(models["kerbschlag_kjm2"].predict(X_input)[0])

st.subheader("Eigenschaftsprognose & Ursachenanalyse (SHAP)")
col1, col2 = st.columns(2)

with col1:
    delta_zug = pred_zug - target_zug
    st.metric(
        label=f"Prognose Zugfestigkeit (Test R² = {metrics['zugfestigkeit_mpa']['r2']})",
        value=f"{pred_zug:.1f} MPa",
        delta=f"{delta_zug:+.1f} MPa vs. Zielwert",
    )
    shap_zug = explainers["zugfestigkeit_mpa"].shap_values(X_input)[0]
    st.pyplot(plot_shap_bar(shap_zug, features, "SHAP-Einfluss: Zugfestigkeit", "MPa"))

with col2:
    delta_impact = pred_impact - target_impact
    st.metric(
        label=f"Prognose Kerbschlagzähigkeit (Test R² = {metrics['kerbschlag_kjm2']['r2']})",
        value=f"{pred_impact:.1f} kJ/m²",
        delta=f"{delta_impact:+.1f} kJ/m² vs. Zielwert",
    )
    shap_impact = explainers["kerbschlag_kjm2"].shap_values(X_input)[0]
    st.pyplot(plot_shap_bar(shap_impact, features, "SHAP-Einfluss: Kerbschlagzähigkeit", "kJ/m²"))

st.divider()

# --- 2. 로컬 LLM 기반 실험 노트 검색 & 요약 ---
st.subheader("Lokaler Labornotizen-Assistent (On-Premise / Ollama)")
tab_qa, tab_memo = st.tabs(["Frage an Labornotizen", "Rezeptur-Kurzbewertung generieren"])

with tab_qa:
    question = st.text_input(
        "Frage zu früheren Versuchen oder Prozessparametern:",
        value="Worauf muss bei >15% Rezyklat-PP und Glasfaser geachtet werden?",
    )
    if st.button("Lokal suchen & beantworten"):
        with st.spinner("Lokales LLM wertet relevante Labornotizen aus..."):
            answer, sources = answer_question(question, model=ollama_model)
        st.markdown(answer)
        with st.expander("Herangezogene Labornotizen"):
            for s in sources:
                st.markdown(f"**{s['filename']}** (Relevanz: {s['score']:.2f})")
                st.code(s["text"], language=None)

with tab_memo:
    st.write("Erstellt eine kurze technische Einschätzung aus aktueller Rezeptur, ML-Prognose und passenden Labornotizen.")
    if st.button("Kurzbewertung erstellen"):
        with st.spinner("Lokales LLM erstellt Bewertung..."):
            summary, sources = generate_summary(recipe, pred_zug, pred_impact, model=ollama_model)
        st.markdown(summary)
        with st.expander("Verwendete Labornotizen"):
            for s in sources:
                st.markdown(f"**{s['filename']}**")
                st.code(s["text"], language=None)

st.divider()
st.caption(
    "Hinweis: Aus Vertraulichkeitsgründen basiert dieser Prototyp auf synthetischen Demodaten "
    "mit physikalisch plausiblen Trends. Alle Berechnungen und LLM-Abfragen laufen vollständig lokal (kein externer API-Transfer)."
)
