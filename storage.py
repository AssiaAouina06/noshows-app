"""Lecture / écriture des 4 fichiers CSV avec pandas (US17).

Limite connue : les CSV gèrent mal les écritures simultanées. Un verrou protège les
écritures dans un seul processus ; pour un usage plus intensif, passer à une vraie base.
"""
import os
import threading

import pandas as pd

SCHEMAS = {
    "users": ["id", "nom", "email", "telephone", "mot_de_passe_hache", "role", "date_inscription"],
    "patients": ["id", "cabinet_id", "nom", "email", "age", "telephone", "genre", "rappel_sms"],
    "rendez_vous": ["id", "cabinet_id", "patient_id", "date", "date_prise", "delai_attente",
                    "jour", "rappel_sms", "radio_realisee", "statut", "source",
                    "doctor_id", "heure", "confirmation"],
    "predictions": ["rdv_id", "probabilite", "niveau", "date"],
    "waitlist": ["id", "user_id", "doctor_id", "date", "age", "genre", "telephone", "cree", "statut"],
    "offers": ["id", "waitlist_id", "user_id", "doctor_id", "date", "heure", "statut", "cree"],
    "notifications": ["id", "user_id", "date", "message", "lu"],
}


class Store:
    def __init__(self, data_dir: str):
        self.dir = data_dir
        self.lock = threading.RLock()
        os.makedirs(data_dir, exist_ok=True)
        for name, cols in SCHEMAS.items():
            if not os.path.exists(self._path(name)):
                pd.DataFrame(columns=cols).to_csv(self._path(name), index=False)
        users = self.read("users")
        if (users["role"] == "cabinet").any():  # ancien rôle « cabinet » -> « admin »
            users.loc[users["role"] == "cabinet", "role"] = "admin"
            self.write("users", users)

    def _path(self, name: str) -> str:
        return os.path.join(self.dir, f"{name}.csv")

    def read(self, name: str) -> pd.DataFrame:
        with self.lock:
            df = pd.read_csv(self._path(name), dtype=str, keep_default_na=False)
        for col in SCHEMAS[name]:
            if col not in df:
                df[col] = ""
        return df[SCHEMAS[name]]

    def write(self, name: str, df: pd.DataFrame):
        with self.lock:
            tmp = self._path(name) + ".tmp"
            df[SCHEMAS[name]].to_csv(tmp, index=False)
            os.replace(tmp, self._path(name))

    def next_id(self, name: str) -> str:
        df = self.read(name)
        ids = pd.to_numeric(df["id"], errors="coerce").dropna()
        return str(int(ids.max()) + 1 if len(ids) else 1)

    def append(self, name: str, rows: list):
        with self.lock:
            df = pd.concat([self.read(name), pd.DataFrame(rows, dtype=str)], ignore_index=True)
            self.write(name, df)
