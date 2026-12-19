from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
NOTES_DIR = Path("notes")
DATA_DIR.mkdir(exist_ok=True)
NOTES_DIR.mkdir(exist_ok=True)


def generate_dataset(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    glasfaser = rng.uniform(0, 40, n_samples)
    rezyklat = rng.uniform(0, 40, n_samples)
    modifier = rng.uniform(0, 15, n_samples)
    additiv = rng.uniform(1, 5, n_samples)
    pp_neuware = 100.0 - (glasfaser + rezyklat + modifier + additiv)
    temp_c = rng.uniform(200, 240, n_samples)

    # 물리적 경향성을 반영한 인장강도 (Zugfestigkeit, MPa)
    coupling_boost = 0.14 * glasfaser * (np.minimum(additiv, 3.0) / 3.0)
    excess_additiv_penalty = -0.6 * np.maximum(0.0, additiv - 3.5)
    thermal_deg = -0.03 * np.maximum(0.0, temp_c - 228.0) * np.maximum(0.0, rezyklat - 12.0)
    cold_penalty = -0.25 * np.maximum(0.0, 208.0 - temp_c)

    zugfestigkeit = (
        32.0
        + 1.35 * glasfaser
        + coupling_boost
        - 0.85 * modifier
        - 0.18 * rezyklat
        + excess_additiv_penalty
        + thermal_deg
        + cold_penalty
        + rng.normal(0, 1.8, n_samples)
    )
    zugfestigkeit = np.clip(zugfestigkeit, 18.0, 110.0)

    # 물리적 경향성을 반영한 노치 충격강도 (Kerbschlagzähigkeit, kJ/m²)
    impact_thermal_deg = -0.008 * np.maximum(0.0, temp_c - 228.0) * np.maximum(0.0, rezyklat - 12.0)
    kerbschlag = (
        6.5
        + 0.85 * modifier
        + 0.06 * glasfaser
        - 0.0022 * (glasfaser ** 2)
        - 0.06 * rezyklat
        + 0.35 * np.minimum(additiv, 3.0)
        + impact_thermal_deg
        + rng.normal(0, 0.55, n_samples)
    )
    kerbschlag = np.clip(kerbschlag, 2.0, 28.0)

    df = pd.DataFrame(
        {
            "glasfaser_pct": np.round(glasfaser, 2),
            "rezyklat_pct": np.round(rezyklat, 2),
            "modifier_pct": np.round(modifier, 2),
            "additiv_pct": np.round(additiv, 2),
            "pp_neuware_pct": np.round(pp_neuware, 2),
            "temp_c": np.round(temp_c, 1),
            "zugfestigkeit_mpa": np.round(zugfestigkeit, 2),
            "kerbschlag_kjm2": np.round(kerbschlag, 2),
        }
    )
    df.to_csv(DATA_DIR / "compounds.csv", index=False)
    return df


def generate_lab_notes() -> None:
    notes = {
        "versuch_2025_01_rezyklat_trocknung.txt": (
            "Versuchsbericht #2025-01 | Thema: PP-Rezyklat (>15%) mit Glasfaser\n"
            "Bei Rezepturen mit mehr als 15% Rezyklat-PP in Kombination mit 20-30% Glasfaser "
            "traten ohne ausreichende Vortrocknung vereinzelte Blasenbildung und Oberflächenfehler auf. "
            "Empfehlung: Rezyklat-Anteil vor der Extrusion mindestens 3 Stunden bei 80 °C vortrocknen."
        ),
        "versuch_2025_02_haftvermittler.txt": (
            "Versuchsbericht #2025-02 | Thema: Dosierung Haftvermittler (MA-g-PP)\n"
            "Für glasfaserverstärkte PP-Compounds liegt das Optimum des Haftvermittlers bei 2,0 bis 3,0%. "
            "Dosierungen über 3,5% brachten keinen weiteren Gewinn bei der Zugfestigkeit, "
            "führten jedoch zu leichtem Abfall der Steifigkeit und unnötigen Rohstoffkosten."
        ),
        "versuch_2025_03_extrusionstemperatur.txt": (
            "Versuchsbericht #2025-03 | Thema: Temperaturführung bei Rezyklat-Compounds\n"
            "Extrusionstemperaturen über 230 °C führten bei Rezyklat-Anteilen ab ca. 15% zu "
            "thermischem Abbau, leichter Vergilbung, Geruchsbildung und einem messbaren Abfall der "
            "Kerbschlagzähigkeit. Empfohlenes Prozessfenster: 215-225 °C."
        ),
        "versuch_2025_04_schlagzaehmodifikator.txt": (
            "Versuchsbericht #2025-04 | Thema: Balance Zugfestigkeit vs. Kerbschlagzähigkeit\n"
            "Die Zugabe von 6-10% Schlagzähmodifikator (POE) verbessert die Charpy-Kerbschlagzähigkeit "
            "deutlich und erfüllt typische Anforderungen für Automobil-Innenraumteile. "
            "Gleichzeitig sinkt die Zugfestigkeit; dies kann durch ca. 3-5% zusätzliche Glasfaser kompensiert werden."
        ),
        "versuch_2025_05_hoher_glasfaseranteil.txt": (
            "Versuchsbericht #2025-05 | Thema: Verarbeitung bei >30% Glasfaser\n"
            "Bei Glasfaseranteilen über 30% steigt der Verschleiß an der Schnecke und die Gefahr von "
            "Faserbruch bei zu hoher Schneckendrehzahl. Eine schonende Dosierung über den Seitenbeschicker "
            "und moderate Drehzahl sichern die volle Zugfestigkeit."
        ),
        "versuch_2025_06_chargenschwankung_rezyklat.txt": (
            "Versuchsbericht #2025-06 | Thema: Chargenschwankungen bei Post-Industrial-Rezyklat\n"
            "Rezyklat-Chargen zeigen eine breitere Streuung beim Schmelzflussindex (MFI) und neigen bei "
            "Anteilen ab 25% zu erhöhter Sprödigkeit. Bei kritischen Bauteilen sollten 2-4% "
            "Schlagzähmodifikator als Puffer eingeplant werden."
        ),
    }
    for filename, content in notes.items():
        (NOTES_DIR / filename).write_text(content, encoding="utf-8")


if __name__ == "__main__":
    df = generate_dataset()
    generate_lab_notes()
    print(f"Datensatz erstellt: {len(df)} Zeilen -> data/compounds.csv")
    print(f"Labornotizen erstellt: {len(list(NOTES_DIR.glob('*.txt')))} Dateien -> notes/")
