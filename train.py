"""Entraînement / réentraînement du modèle (US09, US10, US22).

Usage :
    python train.py --demo                      # jeu de données synthétique (démonstration)
    python train.py --data data/data_clean.csv  # vos données (csv ou xlsx)

Le fichier de données doit contenir (noms souples, voir ALIASES) :
    age, délai d'attente (ou dates), rappel SMS, radio réalisée, genre, jour, cible no_show (0/1).
"""
import argparse
import json
import os
import unicodedata
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from ml import NUM_COLS, RAW_COLUMNS, ModelStore, encode

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
TRAINING_CSV = os.path.join(BASE, "data", "training_data.csv")

# Noms de colonnes reconnus (après mise en minuscules, sans accents ni espaces)
ALIASES = {
    "age": ["age"],
    "delai_attente": ["delaiattente", "delaidattente", "delai", "waitingdays", "waitingtime"],
    "rappel_sms": ["rappelsms", "smsrecu", "smsreceived", "sms", "rappel"],
    "radio_realisee": ["radiodentairerealisee", "radiorealisee", "radio", "radiodentaire"],
    "genre": ["genre", "sexe", "gender", "sex"],
    "jour_semaine": ["joursemaine", "jour", "dayofweek", "weekday"],
    "no_show": ["noshow", "nonpresentation", "absent", "absence", "cible", "target"],
    "date_prise": ["dateprise", "scheduledday", "dateprisedurdv", "datedeprise", "jourprogramme"],
    "date_rdv": ["daterdv", "appointmentday", "datedurdv", "daterendezvous", "jourderendezvous"],
}


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return "".join(ch for ch in s.lower() if ch.isalnum())


def load_dataset(path: str) -> pd.DataFrame:
    """Lit un csv/xlsx et le ramène aux colonnes RAW_COLUMNS + no_show."""
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    lookup = {_norm(c): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for target, names in ALIASES.items():
        for n in names:
            if n in lookup:
                out[target] = df[lookup[n]]
                break
    # Dérivations possibles à partir des dates
    if "date_prise" in out and "date_rdv" in out:
        dp = pd.to_datetime(out["date_prise"], errors="coerce").dt.tz_localize(None)
        dr = pd.to_datetime(out["date_rdv"], errors="coerce").dt.tz_localize(None)
        if "delai_attente" not in out:
            out["delai_attente"] = (dr.dt.normalize() - dp.dt.normalize()).dt.days
        if "jour_semaine" not in out:
            out["jour_semaine"] = dr.dt.dayofweek
    # Valeurs textuelles -> numériques
    yes = {"oui", "yes", "y", "true", "1", "vrai", "o"}
    for col in ("rappel_sms", "radio_realisee", "no_show"):
        if col in out and not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype(str).map(lambda v: 1 if _norm(v) in yes else 0)
    missing = [c for c in RAW_COLUMNS + ["no_show"] if c not in out]
    if missing:
        raise ValueError(
            f"Colonnes introuvables dans {os.path.basename(path)} : {missing}. "
            f"Colonnes lues : {list(df.columns)}. Adaptez ALIASES dans train.py."
        )
    out = out[RAW_COLUMNS + ["no_show"]].dropna()
    out = out[(out["age"] >= 0) & (out["age"] <= 100) & (out["delai_attente"] >= 0)]
    return out.reset_index(drop=True)


def synthetic_data(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Données fictives pour la démonstration (aucune donnée patient réelle)."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(38, 19, n), 0, 100).round().astype(int)
    delai = np.clip(rng.exponential(10, n), 0, 90).round().astype(int)
    sms = rng.binomial(1, 0.55, n)
    radio = rng.binomial(1, 0.4, n)
    genre = rng.choice(["F", "M"], n, p=[0.62, 0.38])
    jour = rng.choice(range(7), n, p=[0.2, 0.2, 0.2, 0.18, 0.15, 0.07, 0.0])
    z = (-2.0 + 0.045 * delai - 0.018 * (age - 38) - 0.5 * sms - 0.6 * radio
         + 0.25 * (jour == 0) + 0.3 * (jour == 4) + rng.normal(0, 0.6, n))
    p = 1 / (1 + np.exp(-z))
    return pd.DataFrame({
        "age": age, "delai_attente": delai, "rappel_sms": sms, "radio_realisee": radio,
        "genre": genre, "jour_semaine": jour, "no_show": rng.binomial(1, p),
    })


def _candidates():
    return {
        "Régression logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Arbre de décision": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=20,
                                                  class_weight="balanced", random_state=42, n_jobs=1),
        "KNN": KNeighborsClassifier(n_neighbors=25),
    }


def _scores(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def fit_and_compare(raw: pd.DataFrame, old_store: ModelStore | None = None, save: bool = True,
                    demo: bool = False, model_dir: str = MODEL_DIR) -> dict:
    """Sépare 80/20 (stratify, random_state=42), entraîne 4 algorithmes, choisit sur le F1.

    Le scaler apprend sur l'entraînement seulement. Si `old_store` est fourni, l'ancien modèle
    est évalué sur le même jeu de test et n'est remplacé que si le nouveau n'est pas moins bon.
    """
    y = raw["no_show"].astype(int)
    X_all = encode(raw[RAW_COLUMNS], _columns())
    Xtr, Xte, ytr, yte, raw_tr, raw_te = train_test_split(
        X_all, y, raw, test_size=0.2, stratify=y, random_state=42)
    scaler = MinMaxScaler(clip=True).fit(Xtr[NUM_COLS])
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[NUM_COLS] = scaler.transform(Xtr[NUM_COLS])
    Xte[NUM_COLS] = scaler.transform(Xte[NUM_COLS])

    table, fitted = [], {}
    for name, clf in _candidates().items():
        clf.fit(Xtr, ytr)
        s = _scores(yte, clf.predict(Xte))
        s_train = _scores(ytr, clf.predict(Xtr))
        table.append({"algorithme": name, **s, "f1_train": s_train["f1"]})
        fitted[name] = clf
    best_row = max(table, key=lambda r: (r["f1"], r["recall"]))
    best = best_row["algorithme"]

    old_scores = None
    if old_store is not None and old_store.ready:
        proba = old_store.predict_proba(raw_te[RAW_COLUMNS])
        old_scores = _scores(yte, (proba >= 0.5).astype(int))

    replaced = old_scores is None or best_row["f1"] >= old_scores["f1"]
    result = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "demo": demo,
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "taux_absence": round(float(y.mean()), 4),
        "algorithme": best, "tableau": table,
        "nouveau": {k: best_row[k] for k in ("accuracy", "precision", "recall", "f1")},
        "ancien": old_scores, "remplace": bool(replaced),
    }
    if save and replaced:
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(fitted[best], os.path.join(model_dir, "model.pkl"))
        joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
        with open(os.path.join(model_dir, "columns.json"), "w", encoding="utf-8") as f:
            json.dump(list(Xtr.columns), f)
        with open(os.path.join(model_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def _columns():
    return ["age", "delai_attente", "rappel_sms", "radio_realisee", "genre_M"] + [f"jour_{i}" for i in range(7)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="entraîne sur des données synthétiques")
    ap.add_argument("--data", help="fichier csv/xlsx de données nettoyées")
    args = ap.parse_args()
    if args.data:
        raw, demo = load_dataset(args.data), False
    elif args.demo:
        raw, demo = synthetic_data(), True
    else:
        ap.error("indiquez --demo ou --data <fichier>")
    os.makedirs(os.path.dirname(TRAINING_CSV), exist_ok=True)
    raw.to_csv(TRAINING_CSV, index=False)  # base de réentraînement de l'application
    res = fit_and_compare(raw, demo=demo)
    print(pd.DataFrame(res["tableau"]).to_string(index=False))
    print(f"\nMeilleur modèle : {res['algorithme']} (F1 = {res['nouveau']['f1']}, "
          f"rappel = {res['nouveau']['recall']}). Fichiers écrits dans {MODEL_DIR}")


if __name__ == "__main__":
    main()
