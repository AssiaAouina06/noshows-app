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
        if role in ("admin", "doctor"):  # ces comptes sont créés par le cabinet, pas par l'inscription
            self.app.extensions["create_user"](role, nom, email, pwd)
            return None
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
    c.register("admin", "cab@example.com", "Cabinet Dentaire")
    c.login("cab@example.com")
    return c


# T01 inscription patient -> ligne dans users.csv, mot de passe haché ; admin créé hors inscription
def test_inscription_cree_les_comptes(app):
    c = Client(app)
    c.register("admin", "a@x.com")
    assert "Compte créé" in c.register("patient", "p@x.com").get_data(as_text=True)
    users = pd.read_csv(os.path.join(app.config["DATA_DIR"], "users.csv"))
    assert list(users["role"]) == ["admin", "patient"]
    assert not users["mot_de_passe_hache"].str.contains("motdepasse1").any()


def test_inscription_publique_toujours_patient(app):
    Client(app).post("/inscription", dict(role="admin", nom="Pirate", email="h@x.com",
                                          mot_de_passe="motdepasse1", confirmation="motdepasse1"))
    users = pd.read_csv(os.path.join(app.config["DATA_DIR"], "users.csv"))
    assert list(users["role"]) == ["patient"]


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
    c.register("admin", "a@x.com")
    assert "déjà utilisé" in c.register("patient", "A@x.com").get_data(as_text=True)


# T03 mot de passe trop court / différent / e-mail invalide
def test_inscription_invalide(app):
    c = Client(app)
    html = c.post("/inscription", dict(nom="X", email="pasunemail",
                                       mot_de_passe="court", confirmation="autre")).get_data(as_text=True)
    for msg in ("pas valide", "8 caractères", "différents"):
        assert msg in html


# T04 connexion correcte, mauvais mot de passe, déconnexion
def test_connexion_deconnexion(app):
    c = Client(app)
    c.register("admin", "a@x.com")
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
    cab.register("admin", "c@x.com")
    cab.login("c@x.com")
    assert cab.c.get("/mon-espace").status_code == 403
    assert cab.c.get("/agenda").status_code == 403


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


def next_weekday(n=3):
    d = date.today() + timedelta(days=n)
    while d.weekday() > 4:
        d += timedelta(days=1)
    return d.isoformat()


def book(patient, doc_id, day, heure="09:00", **over):
    form = dict(doctor_id=doc_id, date=day, heure=heure, age="30", genre="F",
                telephone="0600000000", rappel_sms="1")
    form.update(over)
    return patient.post("/reserver", form)


@pytest.fixture
def clinic(app, cabinet):
    """Un admin (cabinet), deux médecins et deux patients connectés séparément."""
    cabinet.post("/medecins", dict(nom="Dr Alaoui", email="alaoui@x.com", mot_de_passe="motdepasse1"))
    cabinet.post("/medecins", dict(nom="Dr Fassi", email="fassi@x.com", mot_de_passe="motdepasse1"))
    users = app.extensions["store"].read("users")
    ids = {r.nom: r.id for r in users.itertuples()}
    pats = []
    for email in ("p1@x.com", "p2@x.com"):
        p = Client(app)
        p.register("patient", email, email.split("@")[0])
        p.login(email)
        pats.append(p)
    return dict(admin=cabinet, alaoui=ids["Dr Alaoui"], fassi=ids["Dr Fassi"], p1=pats[0], p2=pats[1])


# T11 réservation : créneau, prédiction de risque, risque visible du cabinet mais pas du patient
def test_reservation_et_risque(app, clinic):
    day = next_weekday()
    html = book(clinic["p1"], clinic["alaoui"], day).get_data(as_text=True)
    assert "Rendez-vous réservé" in html and "09:00" in html and "À confirmer" in html
    assert "badge" not in html and "risque" not in html.lower()
    st = app.extensions["store"]
    assert len(st.read("predictions")) == 1 and st.read("rendez_vous").loc[0, "doctor_id"] == clinic["alaoui"]
    liste = clinic["admin"].get("/rendez-vous").get_data(as_text=True)
    assert "p1" in liste and "badge" in liste and "Dr Alaoui" in liste
    # le même créneau n'est plus proposé ; un autre médecin reste libre
    assert "plus disponible" in book(clinic["p2"], clinic["alaoui"], day).get_data(as_text=True)
    assert "Rendez-vous réservé" in book(clinic["p2"], clinic["fassi"], day).get_data(as_text=True)


@pytest.mark.parametrize("over,msg", [
    (dict(date=(date.today() - timedelta(days=1)).isoformat()), "jour ouvré"),
    (dict(date=D(200)), "jour ouvré"),
    (dict(heure="03:00"), "plus disponible"),
    (dict(age="500"), "âge"),
])
def test_reservation_invalide(clinic, over, msg):
    assert msg in book(clinic["p1"], clinic["alaoui"], over.pop("date", next_weekday()), **over).get_data(as_text=True)


# T12 confirmer / annuler : seulement ses rendez-vous ; annuler libère le créneau
def test_confirmer_et_annuler(app, clinic):
    day = next_weekday()
    book(clinic["p1"], clinic["alaoui"], day)
    assert clinic["p2"].c.post("/mon-espace/1/annuler", data={"csrf_token": clinic["p2"].token()}).status_code == 404
    assert "Présence confirmée" in clinic["p1"].post("/mon-espace/1/confirmer").get_data(as_text=True)
    assert "annulé" in clinic["p1"].post("/mon-espace/1/annuler").get_data(as_text=True)
    assert "Rendez-vous réservé" in book(clinic["p2"], clinic["alaoui"], day).get_data(as_text=True)
    assert clinic["p1"].c.post("/mon-espace/1/confirmer", data={"csrf_token": clinic["p1"].token()}).status_code == 404


# T13 agenda du médecin : voit le risque de SES rendez-vous seulement
def test_agenda_medecin(app, clinic):
    day = next_weekday()
    book(clinic["p1"], clinic["alaoui"], day)
    book(clinic["p2"], clinic["fassi"], day)
    doc = Client(app)
    doc.login("alaoui@x.com")
    html = doc.get("/agenda").get_data(as_text=True)
    assert "p1" in html and "p2" not in html and "badge" in html
    assert doc.post("/rendez-vous/2/statut", {"statut": "absent"}).status_code == 404
    assert "Statut mis à jour" in doc.post("/rendez-vous/1/statut", {"statut": "présent"}).get_data(as_text=True)
    assert doc.c.get("/saisie").status_code == 403


# T14 liste d'attente : annulation → offre au suivant → accepter / refuser / expirer ; rappels
def test_liste_attente_offre_et_acceptation(app, clinic):
    st, day = app.extensions["store"], next_weekday()
    book(clinic["p1"], clinic["alaoui"], day)
    wl = dict(doctor_id=clinic["alaoui"], date=day, age="40", genre="M", telephone="0611111111")
    r = clinic["p2"].post("/liste-attente", wl).get_data(as_text=True)
    assert "serez prévenu" in r
    assert "déjà" in clinic["p2"].post("/liste-attente", wl).get_data(as_text=True)
    clinic["p1"].post("/mon-espace/1/annuler")
    offers = st.read("offers")
    assert len(offers) == 1 and offers.loc[0, "statut"] == "proposé" and offers.loc[0, "heure"] == "09:00"
    assert "Créneaux proposés" in clinic["p2"].get("/mon-espace").get_data(as_text=True)
    assert "plus disponible" in book(clinic["p1"], clinic["alaoui"], day).get_data(as_text=True)
    clinic["p2"].post("/offres/1/accepter")
    rdv = st.read("rendez_vous")
    new = rdv[rdv["statut"] == "à venir"].iloc[0]
    assert new["heure"] == "09:00" and new["confirmation"] == "confirmé" and new["doctor_id"] == clinic["alaoui"]
    assert st.read("offers").loc[0, "statut"] == "accepté"


def test_offre_refusee_puis_expiree(app, clinic):
    st, day = app.extensions["store"], next_weekday()
    book(clinic["p1"], clinic["alaoui"], day)
    wl = dict(doctor_id=clinic["alaoui"], date=day, age="40", genre="M", telephone="0611111111")
    clinic["p2"].post("/liste-attente", wl)
    clinic["p1"].post("/mon-espace/1/annuler")
    clinic["p2"].post("/offres/1/refuser")
    assert st.read("offers").loc[0, "statut"] == "refusé"
    book(clinic["p1"], clinic["alaoui"], day, heure="10:00")
    clinic["p2"].post("/liste-attente", dict(wl, doctor_id=clinic["alaoui"]))
    clinic["p1"].post("/mon-espace/2/annuler")
    offers = st.read("offers")
    open_o = offers[offers["statut"] == "proposé"]
    assert len(open_o) == 1
    offers.loc[offers["id"] == open_o.iloc[0]["id"], "cree"] = "2000-01-01 00:00"
    st.write("offers", offers)
    clinic["p2"].get("/mon-espace")
    assert st.read("offers").set_index("id").loc[open_o.iloc[0]["id"], "statut"] == "expiré"


def test_rappel_et_notifications(app, clinic):
    day = next_weekday()
    book(clinic["p1"], clinic["alaoui"], day)
    assert "Rappel envoyé" in clinic["admin"].post("/rendez-vous/1/rappel").get_data(as_text=True)
    assert "Rappel : rendez-vous" in clinic["p1"].get("/notifications").get_data(as_text=True)
    assert "Rappeler" in clinic["admin"].get("/rendez-vous").get_data(as_text=True)
    assert "rappel(s)" in clinic["admin"].post("/rendez-vous/rappels-eleves").get_data(as_text=True)
    doc = Client(app)
    doc.login("alaoui@x.com")
    clinic["p1"].post("/mon-espace/1/annuler")
    assert "a annulé" in doc.get("/notifications").get_data(as_text=True)


# T12 espace patient : voit ses rendez-vous, jamais la probabilité
def test_espace_patient(app, cabinet):
    cabinet.post("/saisie", patient_form(nom="Amina", email="amina@example.com"))
    p = Client(app)
    p.register("patient", "amina@example.com", "Amina")
    html = p.login("amina@example.com").get_data(as_text=True)
    assert D(10) in html and "Cabinet" in html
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


# T17 import de l'historique du jeu de données dans le stockage (idempotent)
def test_import_dataset(app, cabinet, tmp_path):
    p = tmp_path / "h.csv"
    pd.DataFrame({
        "ID patient": [111, 111, 222], "ID de rendez-vous": [1, 2, 3], "Genre": ["F", "F", "M"],
        "Jour programmé": ["2016-04-25 10:00:00"] * 3,
        "Jour de rendez-vous": ["2016-04-29", "2016-05-02", "2016-04-30"],
        "Age": [30, 30, 50], "SMS_reçu": [1, 0, 0], "Radio dentaire réalisée": ["Oui", "Non", "Oui"],
        "Non-présentation": ["No", "Yes", "No"]}).to_csv(p, index=False)
    runner = app.test_cli_runner()
    args = ["load-data", str(p), "--cabinet", "cab@example.com"]
    assert runner.invoke(args=args).exit_code == 0
    assert runner.invoke(args=args).exit_code == 0  # relancer ne duplique pas
    store = app.extensions["store"]
    rdv = store.read("rendez_vous")
    assert len(store.read("patients")) == 2 and len(rdv) == 3 and len(store.read("predictions")) == 3
    assert sorted(rdv["statut"]) == ["absent", "présent", "présent"]
    assert "3 rendez-vous" in runner.invoke(args=args).output
    assert runner.invoke(args=["load-data", str(p), "--cabinet", "inconnu@x.com"]).exit_code != 0
