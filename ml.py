"""Modèle de prédiction des absences : encodage, chargement, prédiction.

Les artefacts (model.pkl, scaler.pkl, columns.json) viennent des sprints 1 et 2.
Le prétraitement ci-dessous doit rester identique à celui du notebook :
si vos colonnes diffèrent, adaptez RAW_COLUMNS / encode() et relancez train.py.
"""
import json
import os
import threading

import joblib
import numpy as np
import pandas as pd

# Colonnes "brutes" attendues par l'application
RAW_COLUMNS = ["age", "delai_attente", "rappel_sms", "radio_realisee", "genre", "jour_semaine"]
NUM_COLS = ["age", "delai_attente"]  # colonnes passées au scaler
JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

# Seuils de risque (à valider avec le gestionnaire du cabinet, cf. US14)
SEUIL_MOYEN = 0.35
SEUIL_ELEVE = 0.50


def niveau_risque(p: float) -> str:
    """Retourne 'faible' (vert), 'moyen' (orange) ou 'élevé' (rouge)."""
    if p >= SEUIL_ELEVE:
        return "élevé"
    if p >= SEUIL_MOYEN:
        return "moyen"
    return "faible"


def classe_css(niveau: str) -> str:
    return {"faible": "vert", "moyen": "orange", "élevé": "rouge"}.get(niveau, "vert")


def encode(raw: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Tableau brut -> tableau 100 % numérique, colonnes dans l'ordre de l'entraînement."""
    df = pd.DataFrame(index=raw.index)
    df["age"] = pd.to_numeric(raw["age"]).clip(0, 100)
    df["delai_attente"] = pd.to_numeric(raw["delai_attente"]).clip(lower=0)
    df["rappel_sms"] = pd.to_numeric(raw["rappel_sms"]).astype(int)
    df["radio_realisee"] = pd.to_numeric(raw["radio_realisee"]).astype(int)
    df["genre_M"] = (raw["genre"].astype(str).str.upper().str[0] == "M").astype(int)
    jour = pd.to_numeric(raw["jour_semaine"]).astype(int)
    for i in range(7):
        df[f"jour_{i}"] = (jour == i).astype(int)
    return df.reindex(columns=columns, fill_value=0)


class ModelStore:
    """Charge model.pkl / scaler.pkl / columns.json une seule fois (US17)."""

    def __init__(self, model_dir: str):
        self.dir = model_dir
        self.lock = threading.Lock()
        self.model = self.scaler = None
        self.columns = []
        self.metrics = {}
        self.load()

    @property
    def paths(self):
        return {n: os.path.join(self.dir, n) for n in
                ("model.pkl", "scaler.pkl", "columns.json", "metrics.json")}

    @property
    def ready(self) -> bool:
        return self.model is not None

    @property
    def is_demo(self) -> bool:
        return bool(self.metrics.get("demo", False))

    def load(self):
        p = self.paths
        with self.lock:
            if all(os.path.exists(p[n]) for n in ("model.pkl", "scaler.pkl", "columns.json")):
                self.model = joblib.load(p["model.pkl"])
                self.scaler = joblib.load(p["scaler.pkl"])
                with open(p["columns.json"], encoding="utf-8") as f:
                    self.columns = json.load(f)
                if os.path.exists(p["metrics.json"]):
                    with open(p["metrics.json"], encoding="utf-8") as f:
                        self.metrics = json.load(f)
            else:
                self.model = self.scaler = None

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        """Probabilité d'absence (classe 1) pour chaque ligne du tableau brut."""
        if not self.ready:
            raise RuntimeError("Modèle introuvable : lancez `python train.py --demo`.")
        X = encode(raw, self.columns)
        X[NUM_COLS] = self.scaler.transform(X[NUM_COLS])
        return self.model.predict_proba(X)[:, 1]
