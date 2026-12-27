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
   `python train.py --data data/data_clean.csv`
   Le fichier doit contenir : âge, délai d'attente (ou dates de prise et de rendez-vous), rappel SMS,
   radio dentaire réalisée, genre, jour de la semaine, et la cible (non-présentation). Les noms sont
   reconnus de façon souple ; sinon le script liste les colonnes lues et vous ajustez `ALIASES` dans `train.py`.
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

## Ce que fait chaque rôle
- **Cabinet** : tableau de bord, saisie d'un patient (probabilité + conseil), import CSV (modèle téléchargeable,
  lignes invalides signalées), liste triée par risque avec export CSV, marquage présent / absent, réentraînement.
- **Patient** : voit uniquement ses rendez-vous à venir (rapprochés par son e-mail) et ses rappels,
  **jamais** la probabilité de risque.

## Limites connues
- Les CSV gèrent mal les écritures simultanées : acceptable pour ce projet, à remplacer par une vraie base si l'usage grandit.
- Pas de limitation du nombre de tentatives de connexion ni de réinitialisation du mot de passe.
- Le design suit la charte du sprint 3, mais **le fichier Figma reste à produire** (US16) : l'application peut servir de référence.
- Le modèle est partagé entre cabinets ; le réentraînement n'utilise que des caractéristiques anonymes (âge, délai, SMS…), jamais les noms.
