"""Application Flask « Medical Appointment No-Shows » (sprints 3 à 5).

Trois rôles : « patient » (réserve, confirme, annule), « doctor » (son agenda et le risque de ses
rendez-vous) et « admin » (cabinet : saisie, import, liste triée par risque, médecins,
réentraînement). Données dans 4 fichiers CSV.
"""
import csv
import io
import os
import re
import secrets
import unicodedata
from datetime import date, datetime, timedelta
from functools import wraps

import click
import pandas as pd
from flask import (Flask, Response, abort, flash, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import ml
import notify as channels
import train
from ml import JOURS, ModelStore, classe_css, niveau_risque
from seed import import_dataset
from storage import Store

BASE = os.path.dirname(os.path.abspath(__file__))
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_IMPORT_ROWS = 2000
MAX_JOURS = 60
OFFER_TTL_MIN = 120
SLOTS = [f"{h:02d}:{m}" for h in (9, 10, 11, 14, 15, 16, 17) for m in ("00", "30")]
TEMPLATE_CSV = ("nom;age;genre;telephone;email;rappel_sms;radio_realisee;date_prise;date_rdv\n"
                "Amina Benali;34;F;0600000000;amina@example.com;oui;non;2026-12-20;2026-12-30\n")


# ----------------------------------------------------------------------------- utilitaires
def parse_date(value):
    value = str(value or "").strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def parse_bool(value) -> bool:
    return unicodedata.normalize("NFKD", str(value or "")).strip().lower() in {
        "1", "oui", "o", "yes", "y", "true", "vrai", "on", "x"}


def clean_header(h: str) -> str:
    s = unicodedata.normalize("NFKD", str(h)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def max_id(df: pd.DataFrame) -> int:
    ids = pd.to_numeric(df["id"], errors="coerce").dropna()
    return int(ids.max()) if len(ids) else 0


def validate_entry(d: dict):
    """Contrôle une saisie de rendez-vous. Retourne (données nettoyées, liste d'erreurs)."""
    errors, out = [], {}
    nom = str(d.get("nom", "")).strip()
    if len(nom) < 2:
        errors.append("Le nom du patient est obligatoire.")
    out["nom"] = nom[:80]
    try:
        age = int(float(str(d.get("age", "")).replace(",", ".")))
        if not 0 <= age <= 100:
            raise ValueError
        out["age"] = age
    except ValueError:
        errors.append("L'âge doit être un nombre entre 0 et 100.")
    tel = re.sub(r"[\s.\-]", "", str(d.get("telephone", "")))
    if tel and not re.fullmatch(r"\+?\d{6,15}", tel):
        errors.append("Le téléphone doit contenir 6 à 15 chiffres.")
    out["telephone"] = tel
    email = str(d.get("email", "")).strip().lower()
    if email and not EMAIL_RE.match(email):
        errors.append("L'e-mail du patient n'est pas valide.")
    out["email"] = email
    genre = str(d.get("genre", "F")).strip().upper()[:1]
    out["genre"] = genre if genre in ("F", "M") else "F"
    out["rappel_sms"] = parse_bool(d.get("rappel_sms"))
    out["radio_realisee"] = parse_bool(d.get("radio_realisee"))
    d_rdv = parse_date(d.get("date_rdv"))
    d_prise = parse_date(d.get("date_prise")) or date.today()
    if d_rdv is None:
        errors.append("La date du rendez-vous est obligatoire (AAAA-MM-JJ).")
    elif d_rdv < d_prise:
        errors.append("Le rendez-vous ne peut pas être avant sa prise.")
    out["date_rdv"], out["date_prise"] = d_rdv, d_prise
    return out, errors


# ----------------------------------------------------------------------------- application
def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        DATA_DIR=os.path.join(BASE, "data"),
        MODEL_DIR=os.path.join(BASE, "model"),
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    app.config.update(config or {})
    os.makedirs(app.config["DATA_DIR"], exist_ok=True)

    key = os.environ.get("NOSHOWS_SECRET")
    if not key:  # clé persistante pour que les sessions survivent aux redémarrages
        kp = os.path.join(app.config["DATA_DIR"], ".secret_key")
        if not os.path.exists(kp):
            with open(kp, "w") as f:
                f.write(secrets.token_hex(32))
        with open(kp) as f:
            key = f.read().strip()
    app.secret_key = key

    store = Store(app.config["DATA_DIR"])
    model = ModelStore(app.config["MODEL_DIR"])  # chargé une seule fois au démarrage
    app.extensions["store"], app.extensions["model"] = store, model
    app.extensions["create_user"] = lambda *a, **kw: create_user(*a, **kw)

    @app.cli.command("load-data")
    @click.argument("path", type=click.Path(exists=True, dir_okay=False))
    @click.option("--cabinet", required=True, help="e-mail du compte admin qui reçoit les données")
    @click.option("--mot-de-passe-medecins", default="", help="mot de passe des comptes médecins créés (aléatoire si omis)")
    def load_data(path, cabinet, mot_de_passe_medecins):
        """Importe un jeu de données (csv/xlsx) comme patients et rendez-vous passés."""
        users = store.read("users")
        row = users[(users["email"] == cabinet.strip().lower()) & (users["role"] == "admin")]
        if not len(row):
            raise click.ClickException(f"Aucun compte admin avec l'e-mail {cabinet}. Créez-le d'abord (create-user).")
        res = import_dataset(store, model, path,         row.iloc[0]["id"], mot_de_passe_medecins)
        click.echo(f"Importé : {res['patients']} patients, {res['rendez_vous']} rendez-vous, "
                           f"{res['predictions']} prédictions, {res['medecins']} médecins.")

    @app.cli.command("shift-dates")
    @click.option("--passe", default=20, show_default=True, help="jours avant aujourd'hui pour le premier rendez-vous")
    @click.option("--futur", default=20, show_default=True, help="jours après aujourd'hui pour le dernier rendez-vous")
    def shift_dates(passe, futur):
        """Décale les rendez-vous importés pour qu'il y en ait des passés, d'aujourd'hui et à venir."""
        rdv = store.read("rendez_vous")
        m = (rdv["source"] == "dataset") & (rdv["date"].str[:4] == rdv.loc[rdv["source"] == "dataset", "date"].str[:4].mode()[0])
        if not m.any():
            raise click.ClickException("Aucun rendez-vous importé à décaler.")
        d = pd.to_datetime(rdv.loc[m, "date"])
        # décalage multiple de 7 jours : le jour de la semaine (variable du modèle) reste identique
        weeks = round(((pd.Timestamp(date.today()) - pd.Timedelta(days=passe)) - d.min()).days / 7)
        delta = pd.Timedelta(days=7 * weeks)
        new = d + delta
        rdv.loc[m, "date"] = new.dt.strftime("%Y-%m-%d")
        prise = pd.to_datetime(rdv.loc[m, "date_prise"], errors="coerce") + delta
        rdv.loc[m, "date_prise"] = prise.dt.strftime("%Y-%m-%d").fillna("")
        today = date.today().isoformat()
        rdv.loc[m & (rdv["date"] >= today), ["statut", "confirmation"]] = ["à venir", ""]
        store.write("rendez_vous", rdv)
        n = rdv.loc[m]
        click.echo(f"Décalé de {7 * weeks} jours : {(n['date'] < today).sum()} passés, "
                   f"{(n['date'] == today).sum()} aujourd'hui, {(n['date'] > today).sum()} à venir.")

    # -- sécurité : CSRF + en-têtes
    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    @app.before_request
    def protect_and_load_user():
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                abort(400, "Formulaire expiré ou invalide. Rechargez la page.")
        g.user = None
        uid = session.get("uid")
        if uid:
            users = store.read("users")
            row = users[users["id"] == uid]
            if len(row):
                g.user = row.iloc[0].to_dict()
            else:
                session.pop("uid", None)

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.context_processor
    def inject():
        n = 0
        if g.get("user"):
            notes = store.read("notifications")
            n = int(((notes["user_id"] == g.user["id"]) & (notes["lu"] == "0")).sum())
        return {"csrf_token": csrf_token, "user": g.get("user"), "model": model, "nb_notifs": n,
                "classe_css": classe_css, "JOURS": JOURS, "today": date.today().isoformat()}

    @app.template_filter("pct")
    def pct(p):
        return f"{float(p) * 100:.0f} %"

    # -- contrôle d'accès par rôle (US19)
    def login_required(*roles):
        def deco(fn):
            @wraps(fn)
            def wrapper(*a, **kw):
                if g.user is None:
                    flash("Connectez-vous pour accéder à cette page.", "info")
                    return redirect(url_for("connexion", next=request.path))
                if roles and g.user["role"] not in roles:
                    abort(403)
                return fn(*a, **kw)
            return wrapper
        return deco

    def home_for(user):
        return url_for({"admin": "tableau_de_bord", "doctor": "agenda"}.get(user["role"], "espace_patient"))

    def clinic_id() -> str:
        """Cabinet unique : les données appartiennent au premier compte admin."""
        users = store.read("users")
        admins = users[users["role"] == "admin"]
        return admins.iloc[0]["id"] if len(admins) else ""

    def create_user(role, nom, email, pwd, telephone=""):
        store.append("users", [{
            "id": store.next_id("users"), "nom": nom[:80], "email": email, "telephone": telephone,
            "mot_de_passe_hache": generate_password_hash(pwd), "role": role,
            "date_inscription": date.today().isoformat()}])

    @app.cli.command("create-user")
    @click.argument("role", type=click.Choice(["admin", "doctor", "patient"]))
    @click.argument("nom")
    @click.argument("email")
    @click.password_option()
    def create_user_cmd(role, nom, email, password):
        """Crée un compte (admin, médecin ou patient)."""
        email = email.strip().lower()
        if not EMAIL_RE.match(email) or (store.read("users")["email"] == email).any():
            raise click.ClickException("E-mail invalide ou déjà utilisé.")
        create_user(role, nom, email, password)
        click.echo(f"Compte {role} créé : {email}")

    # ------------------------------------------------------------------ pages publiques
    @app.route("/")
    def accueil():
        if g.user:
            return redirect(home_for(g.user))
        return render_template("accueil.html")

    @app.route("/inscription", methods=["GET", "POST"])
    def inscription():
        if g.user:
            return redirect(home_for(g.user))
        form = {}
        if request.method == "POST":
            form = request.form.to_dict()
            nom = form.get("nom", "").strip()
            email = form.get("email", "").strip().lower()
            telephone = re.sub(r"[\s.\-]", "", form.get("telephone", ""))
            pwd, pwd2 = form.get("mot_de_passe", ""), form.get("confirmation", "")
            errors = []
            if len(nom) < 2:
                errors.append("Le nom est obligatoire.")
            if not EMAIL_RE.match(email):
                errors.append("L'e-mail n'est pas valide.")
            if telephone and not re.fullmatch(r"\+?\d{6,15}", telephone):
                errors.append("Le numéro de téléphone doit contenir 6 à 15 chiffres.")
            if len(pwd) < 8:
                errors.append("Le mot de passe doit contenir au moins 8 caractères.")
            if pwd != pwd2:
                errors.append("Les deux mots de passe sont différents.")
            users = store.read("users")
            if email and (users["email"] == email).any():
                errors.append("Cet e-mail est déjà utilisé.")
            if not errors:
                create_user("patient", nom, email, pwd, telephone)  # médecins et admins : créés par l'admin
                flash("Compte créé. Vous pouvez vous connecter.", "ok")
                return redirect(url_for("connexion"))
            for e in errors:
                flash(e, "erreur")
        return render_template("inscription.html", form=form)

    @app.route("/connexion", methods=["GET", "POST"])
    def connexion():
        if g.user:
            return redirect(home_for(g.user))
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            users = store.read("users")
            row = users[users["email"] == email]
            if len(row) and check_password_hash(row.iloc[0]["mot_de_passe_hache"],
                                                request.form.get("mot_de_passe", "")):
                session.clear()
                session["uid"] = row.iloc[0]["id"]
                nxt = request.args.get("next", "")
                if nxt.startswith("/") and not nxt.startswith("//"):
                    return redirect(nxt)
                return redirect(home_for(row.iloc[0]))
            flash("E-mail ou mot de passe incorrect.", "erreur")
        return render_template("connexion.html")

    @app.route("/deconnexion", methods=["POST"])
    def deconnexion():
        session.clear()
        flash("Vous êtes déconnecté.", "ok")
        return redirect(url_for("accueil"))

    # ------------------------------------------------------------------ services rendez-vous
    def add_appointments(cabinet_id: str, entries: list) -> list:
        """Enregistre patients, rendez-vous et prédictions ; retourne les lignes créées."""
        patients = store.read("patients")
        raws, meta = [], []
        for e in entries:
            m = patients[patients["cabinet_id"] == cabinet_id]
            if e["email"]:
                m = m[m["email"] == e["email"]]
            else:
                m = m[(m["nom"].str.lower() == e["nom"].lower()) & (m["telephone"] == e["telephone"])]
            if len(m):
                pid = m.iloc[0]["id"]
                idx = patients.index[patients["id"] == pid][0]
                patients.loc[idx, ["age", "genre", "rappel_sms"]] = [
                    str(e["age"]), e["genre"], str(int(e["rappel_sms"]))]
            else:
                pid = str(max_id(patients) + 1)
                patients = pd.concat([patients, pd.DataFrame([{
                    "id": pid, "cabinet_id": cabinet_id, "nom": e["nom"], "email": e["email"],
                    "age": str(e["age"]), "telephone": e["telephone"], "genre": e["genre"],
                    "rappel_sms": str(int(e["rappel_sms"]))}])], ignore_index=True)
            delai = (e["date_rdv"] - e["date_prise"]).days
            raws.append({"age": e["age"], "delai_attente": delai, "rappel_sms": int(e["rappel_sms"]),
                         "radio_realisee": int(e["radio_realisee"]), "genre": e["genre"],
                         "jour_semaine": e["date_rdv"].weekday()})
            meta.append((pid, delai))
        probas = model.predict_proba(pd.DataFrame(raws))
        store.write("patients", patients)
        rdv = store.read("rendez_vous")
        next_id = max_id(rdv)
        new_rdv, new_pred, results = [], [], []
        for i, (e, (pid, delai), p) in enumerate(zip(entries, meta, probas), start=1):
            rid = str(next_id + i)
            niv = niveau_risque(float(p))
            new_rdv.append({"id": rid, "cabinet_id": cabinet_id, "patient_id": pid,
                            "date": e["date_rdv"].isoformat(), "date_prise": e["date_prise"].isoformat(),
                            "delai_attente": str(delai), "jour": str(e["date_rdv"].weekday()),
                            "rappel_sms": str(int(e["rappel_sms"])),
                            "radio_realisee": str(int(e["radio_realisee"])), "statut": "à venir",
                            "doctor_id": e.get("doctor_id", ""), "heure": e.get("heure", ""),
                            "confirmation": e.get("confirmation", "en attente")})
            new_pred.append({"rdv_id": rid, "probabilite": f"{float(p):.4f}", "niveau": niv,
                             "date": datetime.now().strftime("%Y-%m-%d %H:%M")})
            results.append({"rdv_id": rid, "nom": e["nom"], "probabilite": float(p), "niveau": niv,
                            "date": e["date_rdv"].isoformat(), "delai": delai})
        store.append("rendez_vous", new_rdv)
        store.append("predictions", new_pred)
        return results

    def appointments_table(cabinet_id: str, doctor_id: str = None) -> pd.DataFrame:
        """Rendez-vous du cabinet (ou d'un médecin) + patient + prédiction, triés par risque."""
        rdv = store.read("rendez_vous")
        rdv = rdv[rdv["cabinet_id"] == cabinet_id]
        if doctor_id is not None:
            rdv = rdv[rdv["doctor_id"] == doctor_id]
        pat = store.read("patients")[["id", "nom", "telephone", "email", "age"]].rename(
            columns={"id": "patient_id"})
        pred = store.read("predictions").rename(columns={"rdv_id": "id"})[["id", "probabilite", "niveau"]]
        doc = store.read("users")[["id", "nom"]].rename(columns={"id": "doctor_id", "nom": "medecin"})
        df = (rdv.merge(pat, on="patient_id", how="left").merge(pred, on="id", how="left")
                 .merge(doc, on="doctor_id", how="left"))
        df["medecin"] = df["medecin"].fillna("—")
        df["probabilite"] = pd.to_numeric(df["probabilite"], errors="coerce").fillna(0.0)
        return df.sort_values(["probabilite", "date"], ascending=[False, True]).reset_index(drop=True)

    def need_model():
        if not model.ready:
            flash("Aucun modèle chargé : lancez `python train.py --demo` ou ajoutez model.pkl.", "erreur")
            return True
        return False

    # ------------------------------------------------------------------ espace admin
    @app.route("/tableau-de-bord")
    @login_required("admin")
    def tableau_de_bord():
        df = appointments_table(clinic_id())
        connus = df[df["statut"].isin(["présent", "absent"])]
        taux = float((connus["statut"] == "absent").mean()) if len(connus) else None
        avenir = df[(df["statut"] == "à venir") & (df["date"] >= date.today().isoformat())]
        repart = {n: int((avenir["niveau"] == n).sum()) for n in ("élevé", "moyen", "faible")}
        return render_template("tableau_de_bord.html", taux=taux, n_connus=len(connus),
                               n_avenir=len(avenir), repart=repart, total=len(df),
                               top=avenir.head(5).to_dict("records"))

    @app.route("/saisie", methods=["GET", "POST"])
    @login_required("admin")
    def saisie():
        form = {"genre": "F", "date_prise": date.today().isoformat()}
        if request.method == "POST":
            form = request.form.to_dict()
            clean, errors = validate_entry(form)
            if not errors and need_model():
                errors = ["Modèle indisponible."]
            if errors:
                for e in errors:
                    flash(e, "erreur")
            else:
                res = add_appointments(clinic_id(), [clean])[0]
                return render_template("resultat.html", r=res, patient=clean)
        return render_template("saisie.html", form=form)

    @app.route("/import", methods=["GET", "POST"])
    @login_required("admin")
    def importer():
        report = None
        if request.method == "POST":
            f = request.files.get("fichier")
            if not f or not f.filename.lower().endswith(".csv"):
                flash("Choisissez un fichier .csv.", "erreur")
            elif need_model():
                pass
            else:
                try:
                    raw = pd.read_csv(io.BytesIO(f.read()), sep=None, engine="python",
                                      encoding="utf-8-sig", dtype=str, keep_default_na=False)
                except Exception:
                    raw = None
                    flash("Fichier illisible : vérifiez qu'il s'agit d'un CSV (séparateur ; ou ,).", "erreur")
                if raw is not None:
                    raw.columns = [clean_header(c) for c in raw.columns]
                    missing = [c for c in ("nom", "age", "date_rdv") if c not in raw.columns]
                    if missing:
                        flash(f"Colonnes obligatoires manquantes : {', '.join(missing)}. "
                              "Téléchargez le modèle de fichier.", "erreur")
                    elif len(raw) == 0:
                        flash("Le fichier ne contient aucune ligne.", "erreur")
                    elif len(raw) > MAX_IMPORT_ROWS:
                        flash(f"Fichier trop long (maximum {MAX_IMPORT_ROWS} lignes).", "erreur")
                    else:
                        ok, bad = [], []
                        for i, row in raw.iterrows():
                            clean, errs = validate_entry(row.to_dict())
                            (bad.append((i + 2, row.get("nom", ""), " ".join(errs))) if errs
                             else ok.append(clean))
                        res = add_appointments(clinic_id(), ok) if ok else []
                        report = {"importes": len(res), "erreurs": bad}
                        if res:
                            flash(f"{len(res)} rendez-vous importé(s).", "ok")
        return render_template("import.html", report=report)

    @app.route("/import/modele.csv")
    @login_required("admin")
    def modele_csv():
        return Response(TEMPLATE_CSV, mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=modele_import.csv"})

    @app.route("/rendez-vous")
    @login_required("admin")
    def liste():
        df = appointments_table(clinic_id())
        periode = request.args.get("periode", "avenir")
        if periode == "avenir":
            df = df[df["date"] >= date.today().isoformat()]
        return render_template("liste.html", rows=df.to_dict("records"), periode=periode,
                               seuil_moyen=ml.SEUIL_MOYEN, seuil_eleve=ml.SEUIL_ELEVE)

    @app.route("/rendez-vous/export.csv")
    @login_required("admin")
    def export():
        df = appointments_table(clinic_id())
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=";")
        w.writerow(["nom", "telephone", "date", "probabilite_absence", "niveau_risque", "statut"])
        for r in df.itertuples():
            w.writerow([r.nom, r.telephone, r.date, f"{r.probabilite:.2f}", r.niveau, r.statut])
        return Response("\ufeff" + buf.getvalue(), mimetype="text/csv", headers={
            "Content-Disposition": "attachment; filename=rendez_vous_par_risque.csv"})

    @app.route("/rendez-vous/<rid>/statut", methods=["POST"])
    @login_required("admin", "doctor")
    def statut(rid):
        new = request.form.get("statut", "")
        if new not in ("à venir", "présent", "absent", "annulé"):
            abort(400)
        rdv = store.read("rendez_vous")
        mask = (rdv["id"] == rid) & (rdv["cabinet_id"] == clinic_id())
        if g.user["role"] == "doctor":
            mask &= rdv["doctor_id"] == g.user["id"]  # un médecin ne gère que ses rendez-vous
        if not mask.any():
            abort(404)
        newly = rdv[mask & (rdv["statut"] != "annulé")] if new == "annulé" else rdv.iloc[0:0]
        rdv.loc[mask, "statut"] = new
        if new == "annulé":
            rdv.loc[mask, "confirmation"] = "annulé"
        store.write("rendez_vous", rdv)
        after_cancel(newly)
        flash("Statut mis à jour.", "ok")
        return redirect(request.referrer or home_for(g.user))

    @app.route("/modele", methods=["GET", "POST"])
    @login_required("admin")
    def page_modele():
        result = None
        if request.method == "POST":
            frames = []
            if os.path.exists(train.TRAINING_CSV):
                frames.append(pd.read_csv(train.TRAINING_CSV))
            rdv = store.read("rendez_vous")
            # l'historique importé est déjà dans training_data.csv : ne pas le compter deux fois
            rdv = rdv[rdv["statut"].isin(["présent", "absent"]) & (rdv["source"] != "dataset")]
            if len(rdv):
                pat = store.read("patients")[["id", "age", "genre"]].rename(columns={"id": "patient_id"})
                j = rdv.merge(pat, on="patient_id")
                frames.append(pd.DataFrame({
                    "age": pd.to_numeric(j["age"]), "delai_attente": pd.to_numeric(j["delai_attente"]),
                    "rappel_sms": pd.to_numeric(j["rappel_sms"]),
                    "radio_realisee": pd.to_numeric(j["radio_realisee"]), "genre": j["genre"],
                    "jour_semaine": pd.to_numeric(j["jour"]), "no_show": (j["statut"] == "absent").astype(int)}))
            data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if len(data) < 100 or data.get("no_show", pd.Series(dtype=int)).nunique() < 2:
                flash("Pas assez de données pour réentraîner (au moins 100 lignes, présents et absents).", "erreur")
            else:
                result = train.fit_and_compare(data, old_store=model if model.ready else None,
                                               model_dir=app.config["MODEL_DIR"])
                if result["remplace"]:
                    model.load()
                    flash("Nouveau modèle enregistré et chargé.", "ok")
                else:
                    flash("Le nouveau modèle est moins bon : l'ancien est conservé.", "info")
        return render_template("modele.html", result=result, metrics=model.metrics)

    # ------------------------------------------------------------------ alertes et liste d'attente
    def now_str():
        return datetime.now().strftime("%Y-%m-%d %H:%M")

    def notify(user_id, message):
        """Notification dans l'application, plus e-mail / SMS si configurés (notify.py)."""
        store.append("notifications", [{"id": store.next_id("notifications"), "user_id": user_id,
                                        "date": now_str(), "message": message, "lu": "0"}])
        users = store.read("users")
        u = users[users["id"] == user_id]
        if len(u):
            channels.send_email(u.iloc[0]["email"], "NoShows", message)
            channels.send_sms(u.iloc[0]["telephone"], message)

    def slot_start(day_iso, heure):
        return datetime.strptime(f"{day_iso} {heure}", "%Y-%m-%d %H:%M")

    def offer_slot(doctor_id, day_iso, heure, exclude_user=None):
        """Propose un créneau libéré au premier de la liste d'attente (jamais deux fois au même patient)."""
        if not heure or slot_start(day_iso, heure) <= datetime.now():
            return
        wl, offers = store.read("waitlist"), store.read("offers")
        rdv = store.read("rendez_vous")
        if ((rdv["doctor_id"] == doctor_id) & (rdv["date"] == day_iso) & (rdv["heure"] == heure)
                & (rdv["statut"] != "annulé")).any():
            return  # déjà repris par quelqu'un d'autre
        same = offers[(offers["doctor_id"] == doctor_id) & (offers["date"] == day_iso) & (offers["heure"] == heure)]
        skip = set(same["user_id"]) | {exclude_user}
        cand = wl[(wl["doctor_id"] == doctor_id) & (wl["statut"] == "en attente")
                  & wl["date"].isin(["", day_iso]) & ~wl["user_id"].isin(skip)]
        if cand.empty:
            return
        c = cand.iloc[cand["id"].astype(int).argmin()]
        store.append("offers", [{"id": store.next_id("offers"), "waitlist_id": c["id"], "user_id": c["user_id"],
                                 "doctor_id": doctor_id, "date": day_iso, "heure": heure,
                                 "statut": "proposé", "cree": now_str()}])
        wl.loc[wl["id"] == c["id"], "statut"] = "proposé"
        store.write("waitlist", wl)
        notify(c["user_id"], f"Un créneau s'est libéré le {day_iso} à {heure}. "
                             f"Acceptez-le dans « Mes rendez-vous » dans les {OFFER_TTL_MIN // 60} h.")

    def close_offer(offer_id, statut):
        """Clôt une offre ; le patient retourne en liste d'attente sauf s'il a accepté."""
        offers, wl = store.read("offers"), store.read("waitlist")
        o = offers[offers["id"] == offer_id].iloc[0]
        offers.loc[offers["id"] == offer_id, "statut"] = statut
        wl.loc[wl["id"] == o["waitlist_id"], "statut"] = "servi" if statut == "accepté" else "en attente"
        store.write("offers", offers)
        store.write("waitlist", wl)
        if statut != "accepté":
            offer_slot(o["doctor_id"], o["date"], o["heure"])

    def expire_offers():
        offers = store.read("offers")
        old = offers[offers["statut"] == "proposé"]
        for o in old.itertuples():
            if datetime.now() - datetime.strptime(o.cree, "%Y-%m-%d %H:%M") > timedelta(minutes=OFFER_TTL_MIN) \
                    or slot_start(o.date, o.heure) <= datetime.now():
                close_offer(o.id, "expiré")

    def after_cancel(rdv_rows, exclude_user=None):
        for r in rdv_rows.itertuples():
            offer_slot(r.doctor_id, r.date, r.heure, exclude_user)

    def send_reminder(rdv_row, patients):
        """Demande de confirmation : notification si le patient a un compte, sinon e-mail / SMS directs."""
        p = patients[patients["id"] == rdv_row["patient_id"]]
        if p.empty:
            return None
        p = p.iloc[0]
        msg = (f"Rappel : rendez-vous le {rdv_row['date']}" + (f" à {rdv_row['heure']}" if rdv_row["heure"] else "")
               + ". Merci de le confirmer ou de l'annuler dans « Mes rendez-vous ».")
        users = store.read("users")
        u = users[(users["email"] == p["email"]) & (users["role"] == "patient")] if p["email"] else users.iloc[0:0]
        if len(u):
            notify(u.iloc[0]["id"], msg)
            return "compte"
        if channels.send_email(p["email"], "Rappel de rendez-vous", msg) | channels.send_sms(p["telephone"], msg):
            return "message"
        return None

    @app.route("/rendez-vous/<rid>/rappel", methods=["POST"])
    @login_required("admin", "doctor")
    def rappel(rid):
        rdv = store.read("rendez_vous")
        mask = (rdv["id"] == rid) & (rdv["cabinet_id"] == clinic_id()) & (rdv["statut"] == "à venir")
        if g.user["role"] == "doctor":
            mask &= rdv["doctor_id"] == g.user["id"]
        if not mask.any():
            abort(404)
        if send_reminder(rdv[mask].iloc[0], store.read("patients")):
            flash("Rappel envoyé au patient.", "ok")
        else:
            flash("Impossible de joindre ce patient (pas de compte, d'e-mail ni de SMS configuré).", "erreur")
        return redirect(request.referrer or home_for(g.user))

    @app.route("/rendez-vous/rappels-eleves", methods=["POST"])
    @login_required("admin")
    def rappels_eleves():
        df = appointments_table(clinic_id())
        df = df[(df["statut"] == "à venir") & (df["niveau"] == "élevé") & (df["confirmation"] != "confirmé")
                & (df["date"] >= date.today().isoformat())]
        rdv, pats = store.read("rendez_vous"), store.read("patients")
        sent = sum(bool(send_reminder(rdv[rdv["id"] == r.id].iloc[0], pats)) for r in df.itertuples())
        flash(f"{sent} rappel(s) envoyé(s) sur {len(df)} rendez-vous à risque élevé non confirmés.", "ok")
        return redirect(url_for("liste"))

    @app.route("/notifications")
    @login_required()
    def notifications():
        notes = store.read("notifications")
        mine = notes[notes["user_id"] == g.user["id"]]
        rows = mine.iloc[::-1].to_dict("records")
        notes.loc[notes["user_id"] == g.user["id"], "lu"] = "1"
        store.write("notifications", notes)
        return render_template("notifications.html", rows=rows)

    @app.route("/liste-attente", methods=["GET", "POST"])
    @login_required("patient")
    def liste_attente():
        users = store.read("users")
        docs = users[users["role"] == "doctor"].to_dict("records")
        if request.method == "POST":
            day = request.form.get("date", "")
            clean, errors = validate_entry(dict(request.form, nom=g.user["nom"], email=g.user["email"],
                                                date_rdv=day or date.today().isoformat(), date_prise=date.today().isoformat()))
            if not any(d["id"] == request.form.get("doctor_id") for d in docs):
                errors.append("Choisissez un médecin.")
            if day and (parse_date(day) is None or parse_date(day) < date.today()):
                errors.append("La date souhaitée n'est pas valide.")
            wl = store.read("waitlist")
            if ((wl["user_id"] == g.user["id"]) & (wl["doctor_id"] == request.form.get("doctor_id"))
                    & (wl["date"] == day) & wl["statut"].isin(["en attente", "proposé"])).any():
                errors.append("Vous êtes déjà sur cette liste d'attente.")
            if errors:
                for e in errors:
                    flash(e, "erreur")
            else:
                store.append("waitlist", [{
                    "id": store.next_id("waitlist"), "user_id": g.user["id"], "doctor_id": request.form["doctor_id"],
                    "date": day, "age": str(clean["age"]), "genre": clean["genre"],
                    "telephone": clean["telephone"], "cree": now_str(), "statut": "en attente"}])
                flash("Vous êtes sur la liste d'attente : vous serez prévenu si un créneau se libère.", "ok")
        wl = store.read("waitlist")
        mine = wl[(wl["user_id"] == g.user["id"]) & (wl["statut"].isin(["en attente", "proposé"]))]
        names = {d["id"]: d["nom"] for d in docs}
        entries = [dict(r, medecin=names.get(r["doctor_id"], "?")) for r in mine.to_dict("records")]
        form = {k: v for k, v in request.args.items()}
        known = my_patient_ids()
        if len(known):
            p = known.iloc[0]
            form.setdefault("age", p["age"])
            form.setdefault("genre", p["genre"])
        form.setdefault("telephone", g.user["telephone"])
        return render_template("liste_attente.html", docs=docs, entries=entries, form=form, today=date.today().isoformat())

    @app.route("/liste-attente/<wid>/quitter", methods=["POST"])
    @login_required("patient")
    def quitter_attente(wid):
        wl = store.read("waitlist")
        mask = (wl["id"] == wid) & (wl["user_id"] == g.user["id"])
        if not mask.any():
            abort(404)
        offers = store.read("offers")
        for o in offers[(offers["waitlist_id"] == wid) & (offers["statut"] == "proposé")].itertuples():
            close_offer(o.id, "refusé")
        wl = store.read("waitlist")
        wl.loc[wl["id"] == wid, "statut"] = "retiré"
        store.write("waitlist", wl)
        flash("Vous avez quitté la liste d'attente.", "info")
        return redirect(url_for("liste_attente"))

    def my_open_offer(oid):
        expire_offers()
        offers = store.read("offers")
        m = offers[(offers["id"] == oid) & (offers["user_id"] == g.user["id"]) & (offers["statut"] == "proposé")]
        if m.empty:
            abort(404)
        return m.iloc[0]

    @app.route("/offres/<oid>/accepter", methods=["POST"])
    @login_required("patient")
    def accepter_offre(oid):
        o = my_open_offer(oid)
        day = parse_date(o["date"])
        rdv = store.read("rendez_vous")
        taken = ((rdv["doctor_id"] == o["doctor_id"]) & (rdv["date"] == o["date"]) & (rdv["heure"] == o["heure"])
                 & (rdv["statut"] != "annulé")).any()
        if taken or need_model():
            close_offer(oid, "expiré")
            flash("Ce créneau n'est plus disponible.", "erreur")
            return redirect(url_for("espace_patient"))
        wl = store.read("waitlist")
        w = wl[wl["id"] == o["waitlist_id"]].iloc[0]
        add_appointments(clinic_id(), [dict(
            nom=g.user["nom"], email=g.user["email"], telephone=w["telephone"], age=int(w["age"]), genre=w["genre"],
            rappel_sms=True, radio_realisee=False, date_prise=date.today(), date_rdv=day,
            doctor_id=o["doctor_id"], heure=o["heure"], confirmation="confirmé")])
        close_offer(oid, "accepté")
        flash(f"Créneau accepté : rendez-vous le {o['date']} à {o['heure']}.", "ok")
        return redirect(url_for("espace_patient"))

    @app.route("/offres/<oid>/refuser", methods=["POST"])
    @login_required("patient")
    def refuser_offre(oid):
        my_open_offer(oid)
        close_offer(oid, "refusé")
        flash("Créneau refusé. Vous restez sur la liste d'attente.", "info")
        return redirect(url_for("espace_patient"))

    # ------------------------------------------------------------------ espace admin : médecins
    @app.route("/medecins", methods=["GET", "POST"])
    @login_required("admin")
    def medecins():
        if request.method == "POST":
            nom = request.form.get("nom", "").strip()
            email = request.form.get("email", "").strip().lower()
            pwd = request.form.get("mot_de_passe", "")
            users = store.read("users")
            if len(nom) < 2 or not EMAIL_RE.match(email) or len(pwd) < 8:
                flash("Nom, e-mail valide et mot de passe de 8 caractères minimum sont obligatoires.", "erreur")
            elif (users["email"] == email).any():
                flash("Cet e-mail est déjà utilisé.", "erreur")
            else:
                create_user("doctor", nom, email, pwd)
                flash(f"Compte médecin créé pour {nom}.", "ok")
        users = store.read("users")
        return render_template("medecins.html", docs=users[users["role"] == "doctor"].to_dict("records"))

    # ------------------------------------------------------------------ espace médecin
    @app.route("/agenda")
    @login_required("doctor")
    def agenda():
        df = appointments_table(clinic_id(), doctor_id=g.user["id"])
        df = df[(df["date"] >= date.today().isoformat()) & (df["statut"] == "à venir")]
        df = df.sort_values(["date", "heure"])
        return render_template("agenda.html", rows=df.to_dict("records"),
                               seuil_moyen=ml.SEUIL_MOYEN, seuil_eleve=ml.SEUIL_ELEVE)

    # ------------------------------------------------------------------ espace patient
    def my_patient_ids():
        pat = store.read("patients")
        return pat[(pat["email"] == g.user["email"]) & (pat["cabinet_id"] == clinic_id())]

    def free_slots(doctor_id: str, day: date) -> list:
        rdv = store.read("rendez_vous")
        busy = set(rdv[(rdv["doctor_id"] == doctor_id) & (rdv["date"] == day.isoformat())
                       & (rdv["statut"] != "annulé")]["heure"])
        offers = store.read("offers")
        busy |= set(offers[(offers["doctor_id"] == doctor_id) & (offers["date"] == day.isoformat())
                           & (offers["statut"] == "proposé")]["heure"])  # réservé pour la liste d'attente
        now = datetime.now().strftime("%H:%M")
        return [h for h in SLOTS if h not in busy and (day > date.today() or h > now)]

    @app.route("/reserver", methods=["GET", "POST"])
    @login_required("patient")
    def reserver():
        users = store.read("users")
        docs = users[users["role"] == "doctor"].to_dict("records")
        known = my_patient_ids()
        form = request.form.to_dict() if request.method == "POST" else request.args.to_dict()
        if len(known):
            p = known.iloc[0]
            for k, v in (("age", p["age"]), ("genre", p["genre"]), ("telephone", p["telephone"])):
                form.setdefault(k, v)
        form.setdefault("telephone", g.user["telephone"])
        day = parse_date(form.get("date"))
        doc = next((d for d in docs if d["id"] == form.get("doctor_id")), None)
        if request.method == "POST":
            clean, errors = validate_entry(dict(
                form, nom=g.user["nom"], email=g.user["email"], date_rdv=form.get("date"),
                date_prise=date.today().isoformat()))
            if not clinic_id():
                errors.append("Le cabinet n'est pas encore configuré.")
            if doc is None:
                errors.append("Choisissez un médecin.")
            if day is None or day.weekday() > 4 or not date.today() <= day <= date.today() + timedelta(days=MAX_JOURS):
                errors.append(f"Choisissez un jour ouvré dans les {MAX_JOURS} prochains jours.")
            elif doc and form.get("heure") not in free_slots(doc["id"], day):
                errors.append("Ce créneau n'est plus disponible.")
            if not errors and need_model():
                errors = ["Modèle indisponible."]
            if errors:
                for e in errors:
                    flash(e, "erreur")
            else:
                clean.update(doctor_id=doc["id"], heure=form["heure"])
                add_appointments(clinic_id(), [clean])
                flash(f"Rendez-vous réservé le {day.isoformat()} à {form['heure']} avec {doc['nom']}. "
                      "Merci de le confirmer depuis « Mes rendez-vous ».", "ok")
                return redirect(url_for("espace_patient"))
        slots = free_slots(doc["id"], day) if doc and day and day.weekday() <= 4 and day >= date.today() else []
        return render_template("reserver.html", docs=docs, form=form, doc=doc, day=day, slots=slots,
                               max_date=(date.today() + timedelta(days=MAX_JOURS)).isoformat())

    def own_open_appointment(rid):
        """Rendez-vous à venir appartenant au patient connecté, sinon 404."""
        rdv = store.read("rendez_vous")
        mask = ((rdv["id"] == rid) & (rdv["cabinet_id"] == clinic_id())
                & rdv["patient_id"].isin(my_patient_ids()["id"]) & (rdv["statut"] == "à venir")
                & (rdv["date"] >= date.today().isoformat()))
        if not mask.any():
            abort(404)
        return rdv, mask

    @app.route("/mon-espace/<rid>/confirmer", methods=["POST"])
    @login_required("patient")
    def confirmer(rid):
        rdv, mask = own_open_appointment(rid)
        rdv.loc[mask, "confirmation"] = "confirmé"
        store.write("rendez_vous", rdv)
        flash("Merci, votre présence est confirmée.", "ok")
        return redirect(url_for("espace_patient"))

    @app.route("/mon-espace/<rid>/annuler", methods=["POST"])
    @login_required("patient")
    def annuler(rid):
        rdv, mask = own_open_appointment(rid)
        rows = rdv[mask]
        rdv.loc[mask, ["statut", "confirmation"]] = "annulé"
        store.write("rendez_vous", rdv)
        r = rows.iloc[0]
        if r["doctor_id"]:
            notify(r["doctor_id"], f"{g.user['nom']} a annulé son rendez-vous du {r['date']} {r['heure']}.")
        after_cancel(rows, exclude_user=g.user["id"])
        flash("Rendez-vous annulé. Le créneau est proposé à la liste d'attente.", "info")
        return redirect(url_for("espace_patient"))

    @app.route("/mon-espace")
    @login_required("patient")
    def espace_patient():
        expire_offers()
        offers = store.read("offers")
        docs = store.read("users")[["id", "nom"]].set_index("id")["nom"].to_dict()
        mes_offres = [dict(o, medecin=docs.get(o["doctor_id"], "?")) for o in offers[
            (offers["user_id"] == g.user["id"]) & (offers["statut"] == "proposé")].to_dict("records")]
        rdv = store.read("rendez_vous")
        rdv = rdv[(rdv["cabinet_id"] == clinic_id()) & rdv["patient_id"].isin(my_patient_ids()["id"])]
        users = store.read("users")[["id", "nom"]]
        rdv = rdv.merge(users.rename(columns={"id": "doctor_id", "nom": "medecin"}), on="doctor_id", how="left")
        rdv["medecin"] = rdv["medecin"].fillna("Cabinet")
        rdv = rdv.sort_values(["date", "heure"])
        today = date.today().isoformat()
        # Le patient ne voit jamais la probabilité de risque.
        a_venir = rdv[(rdv["date"] >= today) & (rdv["statut"] == "à venir")]
        passes = rdv[~rdv.index.isin(a_venir.index)]
        return render_template("espace_patient.html", a_venir=a_venir.to_dict("records"),
                               passes=passes.tail(10).to_dict("records"), offres=mes_offres)

    # ------------------------------------------------------------------ erreurs
    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def erreur(e):
        msgs = {400: getattr(e, "description", "Requête invalide."),
                403: "Cette page est réservée à un autre type de compte.",
                404: "Page introuvable.", 413: "Fichier trop volumineux (2 Mo maximum)."}
        return render_template("erreur.html", code=e.code, message=msgs.get(e.code)), e.code

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
