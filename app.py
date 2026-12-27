"""Application Flask « Medical Appointment No-Shows » (sprints 3 à 5).

Deux rôles : « cabinet » (saisie, import, liste triée par risque, réentraînement)
et « patient » (ses rendez-vous à venir). Données dans 4 fichiers CSV.
"""
import csv
import io
import os
import re
import secrets
import unicodedata
from datetime import date, datetime
from functools import wraps

import pandas as pd
from flask import (Flask, Response, abort, flash, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import ml
import train
from ml import JOURS, ModelStore, classe_css, niveau_risque
from storage import Store

BASE = os.path.dirname(os.path.abspath(__file__))
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_IMPORT_ROWS = 2000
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
        return {"csrf_token": csrf_token, "user": g.get("user"), "model": model,
                "classe_css": classe_css, "JOURS": JOURS, "today": date.today().isoformat()}

    @app.template_filter("pct")
    def pct(p):
        return f"{float(p) * 100:.0f} %"

    # -- contrôle d'accès par rôle (US19)
    def login_required(role=None):
        def deco(fn):
            @wraps(fn)
            def wrapper(*a, **kw):
                if g.user is None:
                    flash("Connectez-vous pour accéder à cette page.", "info")
                    return redirect(url_for("connexion", next=request.path))
                if role and g.user["role"] != role:
                    abort(403)
                return fn(*a, **kw)
            return wrapper
        return deco

    def home_for(user):
        return url_for("tableau_de_bord" if user["role"] == "cabinet" else "espace_patient")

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
            role = form.get("role", "")
            nom = form.get("nom", "").strip()
            email = form.get("email", "").strip().lower()
            telephone = re.sub(r"[\s.\-]", "", form.get("telephone", ""))
            pwd, pwd2 = form.get("mot_de_passe", ""), form.get("confirmation", "")
            errors = []
            if role not in ("cabinet", "patient"):
                errors.append("Choisissez un rôle : cabinet ou patient.")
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
                store.append("users", [{
                    "id": store.next_id("users"), "nom": nom[:80], "email": email,
                    "telephone": telephone,
                    "mot_de_passe_hache": generate_password_hash(pwd), "role": role,
                    "date_inscription": date.today().isoformat()}])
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
                            "radio_realisee": str(int(e["radio_realisee"])), "statut": "à venir"})
            new_pred.append({"rdv_id": rid, "probabilite": f"{float(p):.4f}", "niveau": niv,
                             "date": datetime.now().strftime("%Y-%m-%d %H:%M")})
            results.append({"rdv_id": rid, "nom": e["nom"], "probabilite": float(p), "niveau": niv,
                            "date": e["date_rdv"].isoformat(), "delai": delai})
        store.append("rendez_vous", new_rdv)
        store.append("predictions", new_pred)
        return results

    def appointments_table(cabinet_id: str) -> pd.DataFrame:
        """Rendez-vous du cabinet + patient + prédiction, triés par risque décroissant."""
        rdv = store.read("rendez_vous")
        rdv = rdv[rdv["cabinet_id"] == cabinet_id]
        pat = store.read("patients")[["id", "nom", "telephone", "email", "age"]].rename(
            columns={"id": "patient_id"})
        pred = store.read("predictions").rename(columns={"rdv_id": "id"})[["id", "probabilite", "niveau"]]
        df = rdv.merge(pat, on="patient_id", how="left").merge(pred, on="id", how="left")
        df["probabilite"] = pd.to_numeric(df["probabilite"], errors="coerce").fillna(0.0)
        return df.sort_values(["probabilite", "date"], ascending=[False, True]).reset_index(drop=True)

    def need_model():
        if not model.ready:
            flash("Aucun modèle chargé : lancez `python train.py --demo` ou ajoutez model.pkl.", "erreur")
            return True
        return False

    # ------------------------------------------------------------------ espace cabinet
    @app.route("/tableau-de-bord")
    @login_required("cabinet")
    def tableau_de_bord():
        df = appointments_table(g.user["id"])
        connus = df[df["statut"].isin(["présent", "absent"])]
        taux = float((connus["statut"] == "absent").mean()) if len(connus) else None
        avenir = df[(df["statut"] == "à venir") & (df["date"] >= date.today().isoformat())]
        repart = {n: int((avenir["niveau"] == n).sum()) for n in ("élevé", "moyen", "faible")}
        return render_template("tableau_de_bord.html", taux=taux, n_connus=len(connus),
                               n_avenir=len(avenir), repart=repart, total=len(df),
                               top=avenir.head(5).to_dict("records"))

    @app.route("/saisie", methods=["GET", "POST"])
    @login_required("cabinet")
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
                res = add_appointments(g.user["id"], [clean])[0]
                return render_template("resultat.html", r=res, patient=clean)
        return render_template("saisie.html", form=form)

    @app.route("/import", methods=["GET", "POST"])
    @login_required("cabinet")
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
                        res = add_appointments(g.user["id"], ok) if ok else []
                        report = {"importes": len(res), "erreurs": bad}
                        if res:
                            flash(f"{len(res)} rendez-vous importé(s).", "ok")
        return render_template("import.html", report=report)

    @app.route("/import/modele.csv")
    @login_required("cabinet")
    def modele_csv():
        return Response(TEMPLATE_CSV, mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=modele_import.csv"})

    @app.route("/rendez-vous")
    @login_required("cabinet")
    def liste():
        df = appointments_table(g.user["id"])
        periode = request.args.get("periode", "avenir")
        if periode == "avenir":
            df = df[df["date"] >= date.today().isoformat()]
        return render_template("liste.html", rows=df.to_dict("records"), periode=periode,
                               seuil_moyen=ml.SEUIL_MOYEN, seuil_eleve=ml.SEUIL_ELEVE)

    @app.route("/rendez-vous/export.csv")
    @login_required("cabinet")
    def export():
        df = appointments_table(g.user["id"])
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=";")
        w.writerow(["nom", "telephone", "date", "probabilite_absence", "niveau_risque", "statut"])
        for r in df.itertuples():
            w.writerow([r.nom, r.telephone, r.date, f"{r.probabilite:.2f}", r.niveau, r.statut])
        return Response("\ufeff" + buf.getvalue(), mimetype="text/csv", headers={
            "Content-Disposition": "attachment; filename=rendez_vous_par_risque.csv"})

    @app.route("/rendez-vous/<rid>/statut", methods=["POST"])
    @login_required("cabinet")
    def statut(rid):
        new = request.form.get("statut", "")
        if new not in ("à venir", "présent", "absent"):
            abort(400)
        rdv = store.read("rendez_vous")
        mask = (rdv["id"] == rid) & (rdv["cabinet_id"] == g.user["id"])
        if not mask.any():
            abort(404)  # un cabinet ne peut pas toucher aux données d'un autre
        rdv.loc[mask, "statut"] = new
        store.write("rendez_vous", rdv)
        flash("Statut mis à jour.", "ok")
        return redirect(request.referrer or url_for("liste"))

    @app.route("/modele", methods=["GET", "POST"])
    @login_required("cabinet")
    def page_modele():
        result = None
        if request.method == "POST":
            frames = []
            if os.path.exists(train.TRAINING_CSV):
                frames.append(pd.read_csv(train.TRAINING_CSV))
            rdv = store.read("rendez_vous")
            rdv = rdv[rdv["statut"].isin(["présent", "absent"])]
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

    # ------------------------------------------------------------------ espace patient
    @app.route("/mon-espace")
    @login_required("patient")
    def espace_patient():
        pat = store.read("patients")
        pat = pat[pat["email"] == g.user["email"]]
        rdv = store.read("rendez_vous").merge(
            pat[["id", "cabinet_id"]].rename(columns={"id": "patient_id"}),
            on=["patient_id", "cabinet_id"])
        users = store.read("users")[["id", "nom"]].rename(columns={"id": "cabinet_id", "nom": "cabinet"})
        rdv = rdv.merge(users, on="cabinet_id", how="left").sort_values("date")
        today = date.today().isoformat()
        # Le patient ne voit jamais la probabilité de risque : seulement date et rappel.
        a_venir = rdv[(rdv["date"] >= today) & (rdv["statut"] == "à venir")]
        passes = rdv[~rdv.index.isin(a_venir.index)]
        return render_template("espace_patient.html", a_venir=a_venir.to_dict("records"),
                               passes=passes.tail(10).to_dict("records"))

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
