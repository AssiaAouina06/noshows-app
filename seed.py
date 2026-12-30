"""Importe l'historique du jeu de données (data_clean.csv / xlsx) dans le stockage de l'application.

Usage :
    flask --app app load-data data/data/data_clean.csv --cabinet cabinet@exemple.com

Crée les patients (anonymes : « Patient <ID> »), les rendez-vous passés avec leur statut
(présent / absent) et, si un modèle est chargé, leurs prédictions. Relancer la commande
remplace l'import précédent du même cabinet.
"""
import re
import secrets
import unicodedata
from datetime import date

import pandas as pd
from werkzeug.security import generate_password_hash

import train
from ml import niveau_risque
from storage import Store

SOURCE = "dataset"
DATASET_SLOTS = [f"{h:02d}:{m}" for h in (9, 10, 11, 14, 15, 16, 17) for m in ("00", "30")
                 if (h, m) not in ((11, "30"), (17, "30"))]


def _ensure_doctors(store: Store, names, password: str) -> dict:
    """Crée un compte médecin par nom de dentiste du jeu de données (s'il n'existe pas déjà)."""
    users = store.read("users")
    docs = users[users["role"] == "doctor"]
    ids = dict(zip(docs["nom"], docs["id"]))
    for name in sorted(set(names) - set(ids)):
        slug = "".join(c if c.isalnum() else "." for c in unicodedata.normalize("NFKD", name.lower())
                       .encode("ascii", "ignore").decode()).strip(".")
        slug = re.sub(r"\.+", ".", slug).removeprefix("dr.")
        uid = store.next_id("users")
        store.append("users", [{
            "id": uid, "nom": name[:80], "email": f"{slug}@clinique.local", "telephone": "",
            "mot_de_passe_hache": generate_password_hash(password or secrets.token_urlsafe(16)),
            "role": "doctor", "date_inscription": date.today().isoformat()}])
        ids[name] = uid
    return ids


def import_dataset(store: Store, model, path: str, cabinet_id: str, doctor_password: str = "") -> dict:
    df = train.load_dataset(path, full=True)
    for col in ("id_patient", "date_rdv", "date_prise"):
        if col not in df:
            raise ValueError(f"Colonne « {col} » introuvable dans {path}.")
    df["date_rdv"] = pd.to_datetime(df["date_rdv"], errors="coerce").dt.tz_localize(None)
    df["date_prise"] = pd.to_datetime(df["date_prise"], errors="coerce").dt.tz_localize(None)
    df = df.dropna(subset=["date_rdv", "date_prise"]).reset_index(drop=True)
    df["id_patient"] = df["id_patient"].astype(str)

    doctor_ids = {}
    if "dentiste" in df:
        df["dentiste"] = df["dentiste"].astype(str).str.strip()
        doctor_ids = _ensure_doctors(store, df["dentiste"].unique(), doctor_password)

    rdv = store.read("rendez_vous")
    old = rdv[(rdv["cabinet_id"] == cabinet_id) & (rdv["source"] == SOURCE)]
    patients = store.read("patients")
    patients = patients[~patients["id"].isin(old["patient_id"])]
    rdv = rdv[~rdv["id"].isin(old["id"])]
    predictions = store.read("predictions")
    predictions = predictions[~predictions["rdv_id"].isin(old["id"])]

    first = df.drop_duplicates("id_patient").reset_index(drop=True)
    start_p = pd.to_numeric(patients["id"], errors="coerce").max()
    start_p = 0 if pd.isna(start_p) else int(start_p)
    pid = {k: str(start_p + i) for i, k in enumerate(first["id_patient"], start=1)}
    new_patients = pd.DataFrame({
        "id": first["id_patient"].map(pid), "cabinet_id": cabinet_id,
        "nom": "Patient " + first["id_patient"], "email": "", "age": first["age"].astype(int).astype(str),
        "telephone": "", "genre": first["genre"].astype(str).str.upper().str[0],
        "rappel_sms": first["rappel_sms"].astype(int).astype(str)})

    start_r = pd.to_numeric(rdv["id"], errors="coerce").max()
    start_r = 0 if pd.isna(start_r) else int(start_r)
    rid = pd.Series(range(start_r + 1, start_r + 1 + len(df)), index=df.index).astype(str)
    new_rdv = pd.DataFrame({
        "id": rid, "cabinet_id": cabinet_id, "patient_id": df["id_patient"].map(pid),
        "date": df["date_rdv"].dt.date.astype(str), "date_prise": df["date_prise"].dt.date.astype(str),
        "delai_attente": df["delai_attente"].astype(int).astype(str),
        "jour": df["jour_semaine"].astype(int).astype(str),
        "rappel_sms": df["rappel_sms"].astype(int).astype(str),
        "radio_realisee": df["radio_realisee"].astype(int).astype(str),
        "statut": df["no_show"].astype(int).map({1: "absent", 0: "présent"}),         "source": SOURCE,
                "doctor_id": df["dentiste"].map(doctor_ids).fillna("") if doctor_ids else ""})
    if doctor_ids:
                # le jeu de données n'a pas d'heure : on répartit les rendez-vous de chaque médecin sur ses créneaux
                # de la journée, en laissant libres les derniers du matin et de l'après-midi (réservables dans l'app)
                rank = new_rdv.groupby(["doctor_id", "date"]).cumcount()
                new_rdv["heure"] = (rank % len(DATASET_SLOTS)).map(dict(enumerate(DATASET_SLOTS)))
                new_rdv.loc[new_rdv["doctor_id"] == "", "heure"] = ""

    store.write("patients", pd.concat([patients, new_patients], ignore_index=True))
    store.write("rendez_vous", pd.concat([rdv, new_rdv], ignore_index=True))
    n_pred = 0
    if model.ready:
        proba = model.predict_proba(df[train.RAW_COLUMNS])
        stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
        new_pred = pd.DataFrame({
            "rdv_id": rid, "probabilite": [f"{p:.4f}" for p in proba],
            "niveau": [niveau_risque(float(p)) for p in proba], "date": stamp})
        predictions = pd.concat([predictions, new_pred], ignore_index=True)
        n_pred = len(new_pred)
    store.write("predictions", predictions)
    return {"patients": len(new_patients), "rendez_vous": len(new_rdv), "predictions": n_pred,
            "medecins": len(doctor_ids)}
