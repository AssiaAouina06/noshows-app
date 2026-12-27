"""Scénarios de test de l'application complète (US23) : comptes, rôles, saisie, import, prédiction."""
import io
import os
import shutil
import sys
from datetime import date, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train  # noqa: E402
from app import create_app  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda n: (date.today() + timedelta(days=n)).isoformat()  # noqa: E731


@pytest.fixture
def app(tmp_path):
    if not os.path.exists(os.path.join(ROOT, "model", "model.pkl")):
        train.fit_and_compare(train.synthetic_data(), demo=True)
    shutil.copytree(os.path.join(ROOT, "model"), tmp_path / "model")
    return create_app({"TESTING": True, "DATA_DIR": str(tmp_path / "data"),
                       "MODEL_DIR": str(tmp_path / "model")})


class Client:
    def __init__(self, app):
        self.c = app.test_client()
        self.app = app

    def token(self):
        self.c.get("/connexion")
        with self.c.session_transaction() as s:
            return s["csrf"]

    def post(self, url, data=None, **kw):
        data = dict(data or {}, csrf_token=self.token())
        return self.c.post(url, data=data, follow_redirects=True, **kw)

    def get(self, url, **kw):
        return self.c.get(url, follow_redirects=True, **kw)

    def register(self, role, email, nom="Test", pwd="motdepasse1"):
        return self.post("/inscription", dict(role=role, nom=nom, email=email,
                                              mot_de_passe=pwd, confirmation=pwd))

    def login(self, email, pwd="motdepasse1"):
        return self.post("/connexion", dict(email=email, mot_de_passe=pwd))


def patient_form(**over):
    f = dict(nom="Amina Benali", age="34", genre="F", telephone="0600000000",
             email="amina@example.com", rappel_sms="1", date_prise=D(0), date_rdv=D(10))
    f.update(over)
    return f


@pytest.fixture
def cabinet(app):
    c = Client(app)
    c.register("cabinet", "cab@example.com", "Cabinet Dentaire")
    c.login("cab@example.com")
    return c


# T01 inscription cabinet + patient -> lignes dans users.csv, mot de passe haché
def test_inscription_cree_les_comptes(app):
    c = Client(app)
    assert "Compte créé" in c.register("cabinet", "a@x.com").get_data(as_text=True)
    c.register("patient", "p@x.com")
    users = pd.read_csv(os.path.join(app.config["DATA_DIR"], "users.csv"))
    assert list(users["role"]) == ["cabinet", "patient"]
    assert not users["mot_de_passe_hache"].str.contains("motdepasse1").any()


def test_inscription_enregistre_le_telephone(app):
    c = Client(app)
    c.post("/inscription", dict(role="patient", nom="Test", email="tel@x.com",
                               telephone="+33 6 12 34 56 78", mot_de_passe="motdepasse1",
                               confirmation="motdepasse1"))
    users = pd.read_csv(os.path.join(app.config["DATA_DIR"], "users.csv"), dtype=str)
    assert users.loc[0, "telephone"] == "+33612345678"


# T02 e-mail déjà utilisé refusé
def test_email_deja_utilise(app):
    c = Client(app)
    c.register("cabinet", "a@x.com")
    assert "déjà utilisé" in c.register("patient", "A@x.com").get_data(as_text=True)


# T03 mot de passe trop court / différent / rôle absent
def test_inscription_invalide(app):
    c = Client(app)
    html = c.post("/inscription", dict(role="", nom="X", email="pasunemail",
                                       mot_de_passe="court", confirmation="autre")).get_data(as_text=True)
    for msg in ("Choisissez un rôle", "pas valide", "8 caractères", "différents"):
        assert msg in html


# T04 connexion correcte, mauvais mot de passe, déconnexion
def test_connexion_deconnexion(app):
    c = Client(app)
    c.register("cabinet", "a@x.com")
    assert "incorrect" in c.login("a@x.com", "mauvais-mdp").get_data(as_text=True)
    assert "Tableau de bord" in c.login("a@x.com").get_data(as_text=True)
    assert "déconnecté" in c.post("/deconnexion").get_data(as_text=True)
    assert "Connectez-vous" in c.get("/saisie").get_data(as_text=True)


# T05 un patient ne peut pas ouvrir une page du cabinet (403), un cabinet pas l'espace patient
def test_acces_selon_le_role(app):
    p = Client(app)
    p.register("patient", "p@x.com")
    p.login("p@x.com")
    assert p.c.get("/saisie").status_code == 403
    assert p.c.get("/rendez-vous").status_code == 403
    cab = Client(app)
    cab.register("cabinet", "c@x.com")
    cab.login("c@x.com")
    assert cab.c.get("/mon-espace").status_code == 403


# T06 saisie valide -> probabilité, niveau, lignes dans les 3 CSV
def test_saisie_et_prediction(app, cabinet):
    html = cabinet.post("/saisie", patient_form()).get_data(as_text=True)
    assert "probabilité d'absence" in html
    d = app.config["DATA_DIR"]
    pred = pd.read_csv(os.path.join(d, "predictions.csv"))
    assert len(pred) == 1 and 0 <= pred.loc[0, "probabilite"] <= 1
    assert pred.loc[0, "niveau"] in ("faible", "moyen", "élevé")
    assert len(pd.read_csv(os.path.join(d, "patients.csv"))) == 1


# T07 saisies invalides refusées (âge, date passée, nom vide)
@pytest.mark.parametrize("over,msg", [
    ({"age": "150"}, "entre 0 et 100"), ({"age": "abc"}, "entre 0 et 100"),
    ({"nom": ""}, "nom du patient"), ({"date_rdv": D(-3)}, "avant sa prise"),
    ({"date_rdv": ""}, "date du rendez-vous"), ({"telephone": "12ab"}, "Téléphone")])
def test_saisie_invalide(cabinet, over, msg):
    assert msg in cabinet.post("/saisie", patient_form(**over)).get_data(as_text=True)


# T08 le risque augmente avec le délai d'attente et baisse avec SMS (5 cas variés)
def test_cinq_cas_varies(app):
    m = app.extensions["model"]
    cas = pd.DataFrame([
        dict(age=22, delai_attente=60, rappel_sms=0, radio_realisee=0, genre="M", jour_semaine=0),
        dict(age=22, delai_attente=1, rappel_sms=1, radio_realisee=1, genre="M", jour_semaine=2),
        dict(age=70, delai_attente=30, rappel_sms=1, radio_realisee=0, genre="F", jour_semaine=4),
        dict(age=0, delai_attente=0, rappel_sms=0, radio_realisee=0, genre="F", jour_semaine=1),
        dict(age=100, delai_attente=365, rappel_sms=1, radio_realisee=1, genre="F", jour_semaine=6)])
    p = m.predict_proba(cas)
    assert ((p >= 0) & (p <= 1)).all()
    assert p[0] > p[1]


# T09 import CSV : lignes valides importées, invalides signalées, liste triée par risque décroissant
def test_import_et_tri(app, cabinet):
    csv = ("nom;age;genre;telephone;email;rappel_sms;radio_realisee;date_prise;date_rdv\n"
           f"Long delai;20;M;0600000001;;non;non;{D(0)};{D(80)}\n"
           f"Court delai;50;F;0600000002;;oui;oui;{D(0)};{D(1)}\n"
           f"Mauvaise ligne;999;F;;;oui;non;{D(0)};{D(5)}\n")
    html = cabinet.c.post("/import", data={"fichier": (io.BytesIO(csv.encode()), "rdv.csv"),
                                           "csrf_token": cabinet.token()},
                          content_type="multipart/form-data", follow_redirects=True).get_data(as_text=True)
    assert "2</strong> rendez-vous importé" in html and "1</strong> ligne(s) refusée" in html
    page = cabinet.get("/rendez-vous").get_data(as_text=True)
    assert page.index("Long delai") < page.index("Court delai")
    assert "Mauvaise ligne" not in page


# T10 import : mauvais type, colonnes manquantes, fichier vide
def test_import_invalide(cabinet):
    def up(name, content):
        return cabinet.c.post("/import", data={"fichier": (io.BytesIO(content), name),
                                               "csrf_token": cabinet.token()},
                              content_type="multipart/form-data", follow_redirects=True).get_data(as_text=True)
    assert "fichier .csv" in up("x.txt", b"a")
    assert "obligatoires manquantes" in up("x.csv", b"nom;age\nA;3\n")
    assert "aucune ligne" in up("x.csv", b"nom;age;date_rdv\n")


# T11 isolation : un cabinet ne voit ni ne modifie les données d'un autre
def test_isolation_entre_cabinets(app, cabinet):
    cabinet.post("/saisie", patient_form(nom="Patient Secret"))
    autre = Client(app)
    autre.register("cabinet", "autre@example.com", "Autre cabinet")
    autre.login("autre@example.com")
    assert "Patient Secret" not in autre.get("/rendez-vous?periode=tous").get_data(as_text=True)
    assert autre.post("/rendez-vous/1/statut", {"statut": "absent"}).status_code == 404


# T12 espace patient : voit ses rendez-vous, jamais la probabilité
def test_espace_patient(app, cabinet):
    cabinet.post("/saisie", patient_form(nom="Amina", email="amina@example.com"))
    p = Client(app)
    p.register("patient", "amina@example.com", "Amina")
    html = p.login("amina@example.com").get_data(as_text=True)
    assert D(10) in html and "Cabinet Dentaire" in html
    assert "badge" not in html and " %" not in html and "risque" not in html.lower()


# T13 statut présent/absent -> taux d'absence au tableau de bord
def test_statut_et_taux(app, cabinet):
    for i, nom in enumerate(["A", "B"]):
        cabinet.post("/saisie", patient_form(nom=f"Patient {nom}", email=f"{nom}@x.com", date_rdv=D(5 + i)))
    cabinet.post("/rendez-vous/1/statut", {"statut": "absent"})
    cabinet.post("/rendez-vous/2/statut", {"statut": "présent"})
    html = cabinet.get("/tableau-de-bord").get_data(as_text=True)
    assert "50 %" in html


# T14 export CSV et protection CSRF
def test_export_et_csrf(app, cabinet):
    cabinet.post("/saisie", patient_form())
    r = cabinet.get("/rendez-vous/export.csv")
    assert r.mimetype == "text/csv" and "Amina Benali" in r.get_data(as_text=True)
    assert cabinet.c.post("/saisie", data=patient_form()).status_code == 400  # sans jeton


# T15 réentraînement : compare ancien/nouveau et recharge le modèle
def test_reentrainement(app, cabinet):
    shutil.copy(os.path.join(ROOT, "data", "training_data.csv"), os.path.join(app.config["DATA_DIR"], "t.csv")) \
        if os.path.exists(os.path.join(ROOT, "data", "training_data.csv")) else None
    res = train.fit_and_compare(train.synthetic_data(3000, seed=1), old_store=app.extensions["model"],
                                model_dir=app.config["MODEL_DIR"])
    assert res["ancien"] is not None and set(res["nouveau"]) >= {"recall", "f1"}


# T16 chargement du fichier de données : noms de colonnes souples
def test_load_dataset(tmp_path):
    df = pd.DataFrame({"Âge": [30, 40], "Délai d'attente": [3, 9], "SMS reçu": ["oui", "non"],
                       "Radio dentaire réalisée": [1, 0], "Genre": ["F", "M"], "Jour": [1, 2],
                       "Non-présentation": ["non", "oui"]})
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    out = train.load_dataset(str(p))
    assert list(out["no_show"]) == [0, 1] and list(out["rappel_sms"]) == [1, 0]
    df.drop(columns=["Genre"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="genre"):
        train.load_dataset(str(p))
