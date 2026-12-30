# NoShows : application Flask de prédiction des rendez-vous manqués

Application des sprints 3 à 5 : comptes **cabinet** et **patient**, saisie ou import de rendez-vous,
liste triée par risque (vert / orange / rouge), données dans 4 fichiers CSV, réentraînement du modèle.

## Lancer en local
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python train.py --demo          # crée model/ (données FICTIVES, pour tester tout de suite)
flask --app app run             # http://127.0.0.1:5000
pytest                          # 21 tests (US23)
```

## Utiliser VOTRE modèle et VOS données (important)
Le modèle de démonstration n'a aucune valeur médicale. Deux options :

1. **Réentraîner ici** avec votre fichier nettoyé (csv ou xlsx) :
   `python train.py --data data/data` (tous les csv/xlsx du dossier ; les fichiers sans les bonnes colonnes
   sont ignorés) ou `python train.py --data data/data/data_clean.csv` (un seul fichier).
   Le fichier doit contenir : âge, délai d'attente (ou dates de prise et de rendez-vous), rappel SMS,
   radio dentaire réalisée, genre, jour de la semaine, et la cible (non-présentation). Les noms sont
   reconnus de façon souple ; sinon le script liste les colonnes lues et vous ajustez `ALIASES` dans `train.py`.
   Pour retrouver cet historique dans l'application (patients, rendez-vous passés présent / absent,
   taux d'absence du tableau de bord), après avoir créé un compte cabinet :
   `flask --app app load-data data/data/data_clean.csv --cabinet votre@email` (relançable sans doublon).
2. **Garder le `model.pkl` / `scaler.pkl` de votre notebook** : copiez-les dans `model/` avec un
   `columns.json` (liste des colonnes d'entrée, dans l'ordre). Le prétraitement de `ml.py` (`encode`)
   doit alors reproduire celui du notebook ; adaptez `RAW_COLUMNS`, `encode()` et le formulaire
   (`templates/saisie.html`) si vous utilisez d'autres variables (par exemple Quartier).

Seuils de risque : `SEUIL_MOYEN = 0.35` et `SEUIL_ELEVE = 0.50` dans `ml.py` (à valider avec le gestionnaire, US14).

## Structure
| Fichier | Rôle |
|---|---|
| `app.py` | routes, comptes, rôles, import, réentraînement |
| `ml.py` | chargement unique du modèle, encodage, niveaux de risque |
| `train.py` | entraînement, comparaison de 4 algorithmes (split 80/20, `stratify`, `random_state=42`) |
| `storage.py` | lecture / écriture des CSV (verrou d'écriture) |
| `seed.py` | import de l'historique du jeu de données dans le stockage (`flask load-data`) |
| `data/` | `users.csv`, `patients.csv`, `rendez_vous.csv`, `predictions.csv` (créés au démarrage) |
| `templates/`, `static/style.css` | pages et charte (couleurs de risque) |
| `tests/test_app.py` | 21 tests : inscription, connexion, rôles, saisie, import, isolation, CSRF… |

## Mise en ligne sur PythonAnywhere (US24)
1. Envoyez le code sur GitHub (le `.gitignore` exclut déjà `data/*.csv` : **ne publiez jamais de vraies données patients**).
2. PythonAnywhere → *Bash console* : `git clone <votre dépôt>`, puis
   `mkvirtualenv noshows --python=python3.10 && pip install -r requirements.txt && python train.py --data <fichier>`.
3. Onglet *Web* → *Add a new web app* → *Manual configuration* ; indiquez le virtualenv et le dossier du projet.
4. Dans le fichier WSGI, remplacez le contenu par :
   ```python
   import sys; sys.path.insert(0, "/home/VOTRE_NOM/noshows-app")
   import os; os.environ["NOSHOWS_SECRET"] = "une-longue-chaine-aleatoire"
   from wsgi import application
   ```
5. *Reload*, puis testez le lien depuis un autre ordinateur : compte, connexion, import.

## Rôles et parcours
- **Patient** : s'inscrit lui-même (inscription publique = patient uniquement), cherche un dentiste, choisit un
  créneau libre (jours ouvrés, 30 min), voit ses rendez-vous, les **confirme ou les annule** (le créneau est libéré).
  Il ne voit jamais la probabilité de risque.
- **Médecin** : compte créé par l'admin (page *Médecins*). Son *agenda* liste ses rendez-vous à venir avec risque,
  confirmation et statut (présent / absent / annulé).
- **Admin** (ex-« cabinet ») : tableau de bord, saisie, import, liste triée par risque, médecins, réentraînement.
  Créer un compte : `flask --app app create-user admin "Nom" email@exemple.com`. Les anciens comptes « cabinet » deviennent « admin » automatiquement.
À chaque réservation, le modèle calcule le risque (faible / moyen / élevé).
**Liste d'attente et alertes.** Un patient s'inscrit sur `/liste-attente` (médecin + jour souhaité, ou n'importe quel jour). Quand un rendez-vous est annulé (par le patient ou par le cabinet), le créneau est proposé au premier inscrit (« Créneaux proposés » dans *Mon espace* + notification). Il l'accepte (rendez-vous confirmé) ou le refuse ; sans réponse en 2 h il expire et passe au suivant. Le cabinet et les médecins peuvent envoyer un rappel par rendez-vous, ou en bloc pour les risques élevés non confirmés (admin). Les notifications s'affichent dans l'application (🔔) ; l'e-mail et le SMS ne partent que si les variables d'environnement sont définies : `NOSHOWS_SMTP_HOST/PORT/USER/PASSWORD`, `NOSHOWS_MAIL_FROM`, `NOSHOWS_TWILIO_SID/TOKEN/FROM`.

Pas encore faits : radios, historique patient dans la prédiction, test d'une nouvelle prédiction côté admin. (Pas de chatbot.)

## Ce que fait chaque rôle (ancienne version)
- **Cabinet** : tableau de bord, saisie d'un patient (probabilité + conseil), import CSV (modèle téléchargeable,
  lignes invalides signalées), liste triée par risque avec export CSV, marquage présent / absent, réentraînement.
- **Patient** : voit uniquement ses rendez-vous à venir (rapprochés par son e-mail) et ses rappels,
  **jamais** la probabilité de risque.

## Limites connues
- Les CSV gèrent mal les écritures simultanées : acceptable pour ce projet, à remplacer par une vraie base si l'usage grandit.
- Pas de limitation du nombre de tentatives de connexion ni de réinitialisation du mot de passe.
- Le design suit la charte du sprint 3, mais **le fichier Figma reste à produire** (US16) : l'application peut servir de référence.
- Le modèle est partagé entre cabinets ; le réentraînement n'utilise que des caractéristiques anonymes (âge, délai, SMS…), jamais les noms.
