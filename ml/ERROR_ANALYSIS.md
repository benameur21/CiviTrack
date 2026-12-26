# Analyse d’erreurs — CiviTrack (NLP Citizen Complaint Routing)

Ce document regroupe les **échecs représentatifs réellement observés** lors de l’entraînement et de la validation du système **CiviTrack**, classés par **catégorie d’erreur**, avec leurs **causes plausibles** (données, prétraitement, modèle, métrique, ambiguïté de la tâche) et les **correctifs apportés ou envisagés**.

---

## 1. Taxonomie des erreurs observées

| Catégorie | Exemple concret observé | Cause principale | Statut / Correction |
|---|---|---|---|
| **A. Décalage de domaine (*Domain Shift*) sur texte libre** | Plainte *« There's been no public lighting in our street for three days, and it is becoming dangerous at night. »* → **`DistilBERT`** prédit **`Roads & sidewalks`** (`conf = 0.5131`) au lieu de **`Public lighting`**. | **Données + Modèle** : entraîné sur des gabarits NYC 311 très courts (`vocab = 291` mots, ex. *« Street Light Out »*). En texte libre, le mot *« street »* a dominé l’attention au détriment de *« public lighting »*. | **Corrigé** via le vote majoritaire **FAISS-RAG** lorsque `local_conf < 0.70` : les 5 voisins sémantiques ont tous voté **`Public lighting`**. |
| **B. Confusion lexicale intra-template (Baseline & BiLSTM)** | Sur le jeu de test NYC 311 (`3 600` plaintes), **`TF-IDF + LogReg / LinearSVC`** obtient `recall = 0.9889` sur **`Parking & traffic`** (`5/450` erreurs) et `precision = 0.9912` sur **`Public lighting`** (`4` faux positifs). | **Modèle + Prétraitement** : les descripteurs courts partagent des jetons communs (*« street »*, *« light »*, *« signal »*, *« condition »*). Un sac de mots (`TF-IDF`) sépare difficilement *« Traffic Signal »* de *« Street Light »*. | **Partiellement réduit** par le BiLSTM (`0.9994`) et résolu sur le split template par DistilBERT (`1.0000`). |
| **C. Biais d’évaluation (scores artificiellement ~100%)** | Les trois familles atteignent `0.9986`–`1.0000` sur le split stratifié NYC 311. | **Métrique + Données** : le champ `descriptor` provient de listes déroulantes standardisées ; des chaînes exactes apparaissent à la fois dans `train.csv` et `test.csv`. Le **Macro-F1** seul masque le risque de surapprentissage de gabarits. | **Corrigé** dans `ml/evaluate.py` : diagnostic du chevauchement exact (`template overlap`) + benchmark sur **16 plaintes libres inédites**. |
| **D. Artefacts de prétraitement des métadonnées** | Dans le retour JSON initial de FAISS, `location` affichait `"nan"` ou `"BROOKLYN, 11234.0"`. | **Prétraitement** : conversion directe d’un `NaN` pandas en chaîne (`str(...)`) et lecture des codes postaux (`incident_zip`) comme nombres flottants (`float`). | **Corrigé** dans `ml/pipeline.py` (nettoyage `pd.isna` → `null` et suppression du suffixe `.0`). |
| **E. Limite linguistique (EN vs FR / AR)** | Un classifieur `distilbert-base-uncased` (monolingue anglais) échoue à interpréter *« لا توجد إنارة عمومية... »* ou *« éclairage public... »*. | **Modèle + Données** : vocabulaire WordPiece anglais et données NYC 311 exclusivement anglophones. | **Mitigé** par détection de langue + **embeddings multilingues** (`paraphrase-multilingual-MiniLM-L12-v2`) + raisonnement **Groq LLM** (`language != "en"`). |
| **F. Ambiguïté intrinsèque & multi-étiquettes** | Des plaintes réelles peuvent relever de deux services simultanément (ex. *« arbre tombé bloquant la rue »* → `Parks & trees` vs `Roads & sidewalks` ; *« lampadaire cassé et nid-de-poule »*). | **Ambiguïté de la tâche** : la classification **mono-label** impose une seule catégorie alors que la compétence municipale peut se chevaucher (dans `prepare_data.py`, `Damaged Tree` est rattaché à `Roads & sidewalks`). | **Piste d’amélioration** : passer à une classification **multi-label** et conserver un score de confiance pour revue humaine. |
| **G. Défaillance de dépendance API externe (LLM)** | Appel initial à Groq : erreur `404 model_not_found` sur `llama-3.3-70b-versatile`. | **Infrastructure / API** : les identifiants de modèles hébergés évoluent ou sont dépréciés sans préavis. | **Corrigé** par sélection d’un modèle actif (`openai/gpt-oss-120b`) + **repli hors-ligne déterministe** (`--no-groq`). |

---

## 2. Enseignement méthodologique clé

L’échec le plus instructif du projet n’apparaît **pas** dans la matrice de confusion NYC 311 (`1.0000` pour `DistilBERT`), mais dans le **test en conditions réelles** :
- Sur les données standardisées, `TF-IDF`, `BiLSTM` et `DistilBERT` paraissent équivalents (`> 99.8%`).
- Sur une **plainte citoyenne libre** (*« no public lighting in our street for three days »*), `DistilBERT` seul hésite (`0.51`), tandis que la **recherche sémantique dense (FAISS)** retrouve correctement `5/5` voisins **`Public lighting`**.

> **Conclusion :** Dans une tâche de tri municipal, une architecture **hybride** (classifieur local + récupération sémantique **FAISS-RAG** + règles de sécurité + **LLM** + vérification humaine) est nettement plus robuste qu’un classifieur isolé, même si ce dernier affiche un score de `1.00` sur un jeu de test trop homogène.

---

## 3. Pistes d’amélioration priorisées
1. **Données :** enrichir l’entraînement avec un corpus réel de **plaintes en texte libre** (ex. récits citoyens non templatisés ou dataset arabe/français annoté) et évaluer sur un **split groupé par gabarit** (zéro chaîne partagée entre train et test).
2. **Modélisation :** fine-tuner un modèle **multilingue** (`xlm-roberta-base` ou `distilbert-base-multilingual-cased`) pour supprimer le décalage EN/FR/AR au niveau du classifieur.
3. **Tâche :** introduire un mode **multi-label** et calibrer le seuil de confiance pour escalader automatiquement les cas ambigus vers un agent municipal.
4. **Évaluation :** compléter les métriques automatiques par l’annotation humaine via `ml/artifacts/evaluation/human_eval_sheet.csv` (exactitude factuelle, fidélité aux sources, pertinence de l’action, clarté).
