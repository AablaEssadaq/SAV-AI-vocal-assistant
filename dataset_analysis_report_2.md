# Rapport d'Analyse et de Nettoyage de la Dataset
**Sprint 1 : Préparation de la Dataset Originelle**

Ce rapport détaille les résultats de l'exploration et du nettoyage de la dataset *Bitext Sample Customer Support Training Dataset*.

## 1. Vue d'Ensemble
- **Fichier Source :** [Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv](file:///c:/Users/hp/Desktop/EMSI/4e%20Ann%C3%A9e/S8/Projet%20IA/Projet/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv)
- **Fichier Nettoyé :** `cleaned_bitext_dataset.csv`
- **Nombre total de lignes :** 26 872 lignes
- **Colonnes analysées :** `flags`, `instruction`, `category`, `intent`, `response`

## 2. Qualité des Données (Analyse initiale)
La dataset s'est avérée être d'une excellente qualité dès le départ :
- **Valeurs manquantes (Null/NaN) :** 0 valeur manquante dans toutes les colonnes.
- **Doublons :** 0 doublon détecté.

> [!TIP]
> **Qualité Exceptionnelle** : La base de données ne requiert aucune suppression majeure de lignes car elle ne contient ni doublons, ni cellules vides critiques.

## 3. Distribution des Catégories et Intentions (Top 5)
L'analyse montre une répartition équilibrée de la donnée :

**Catégories principales :**
| Catégorie | Fréquence |
| :--- | :--- |
| ACCOUNT | 5 986 |
| ORDER | 3 988 |
| REFUND | 2 992 |
| INVOICE | 1 999 |
| CONTACT | 1 999 |

**Répartition des 27 Intentions (Intents) :**
| Intention | Fréquence |
| :--- | :--- |
| edit_account | 1 000 |
| switch_account | 1 000 |
| check_invoice | 1 000 |
| complaint | 1 000 |
| contact_customer_service | 1 000 |
| delivery_period | 999 |
| registration_problems | 999 |
| check_payment_methods | 999 |
| contact_human_agent | 999 |
| payment_issue | 999 |
| newsletter_subscription | 999 |
| get_invoice | 999 |
| place_order | 998 |
| cancel_order | 998 |
| track_refund | 998 |
| change_order | 997 |
| get_refund | 997 |
| create_account | 997 |
| check_refund_policy | 997 |
| review | 997 |
| set_up_shipping_address | 997 |
| delivery_options | 995 |
| delete_account | 995 |
| recover_password | 995 |
| track_order | 995 |
| change_shipping_address | 973 |
| check_cancellation_fee | 950 |

## 4. Nettoyage Effectué
Bien que la dataset soit propre, les opérations préventives suivantes ont été appliquées via un script Python :
- **Standardisation :** Suppression des espaces superflus (trim/whitespace) au début et à la fin des chaînes de caractères pour les colonnes textuelles critiques.
- **Vérification d'intégrité :** Filtrage appliqué pour s'assurer que les intentions et les réponses ne soient pas vides.

## 5. Prétraitement NLP (Text Mining)
La stratégie de prétraitement (Text Mining) dépendra directement du type de modèle entraîné, comme défini dans le cahier des charges :

### A. Pour le Sprint 2 (Modèle Baseline : TF-IDF + Logistic Regression)
Les algorithmes classiques nécessitent un **nettoyage lourd** pour réduire la taille du vocabulaire et améliorer les performances :
- **Minuscules (Lowercasing) :** Convertir tout le texte en minuscules.
- **Suppression de la ponctuation et caractères spéciaux :** Garder uniquement les mots alphanumériques.
- **Tokenization :** Découpage des phrases en mots.
- **Stop-words :** Suppression des mots vides (le, la, de, and, the, etc.) qui n'apportent pas de sens à l'intention.
- **Lemmatisation / Stemming :** Réduire les mots à leur racine (ex: "factures" -> "facture", "running" -> "run").

### B. Pour les Sprints 3 & 4 (Modèles Transformers : BERT, AraBERT, XLM-RoBERTa)
Les modèles basés sur l'architecture Transformer utilisent leurs propres `Tokenizers` (subword tokenization comme WordPiece ou SentencePiece). Faire un nettoyage trop intensif **dégrade** leurs performances car ils perdent le contexte sémantique :
- **Pas de suppression de ponctuation :** Un point d'interrogation " ?" aide le modèle à comprendre que c'est une question.
- **Pas de suppression des stop-words :** Les Transformers ont besoin de la structure grammaticale complète de la phrase pour les mécanismes d'attention.
- **Low-casing optionnel :** Selon si on utilise un modèle `uncased` (qui met en minuscules) ou `cased` (qui garde la casse originale).

> [!IMPORTANT]
> **Action :** Le nettoyage profond (Text Mining) sera donc implémenté de manière **modulaire**. Nous créerons une fonction de nettoyage spécifique qui sera appliquée uniquement pour le modèle TF-IDF, tandis que les données quasi-brutes (juste nettoyées des espaces superflus) seront conservées pour les modèles BERT et RoBERTa.

## 6. Prochaines Étapes prévues dans le Cahier des Charges
Maintenant que le fichier `cleaned_bitext_dataset.csv` a été généré avec succès en conservant l'intégrité de 26 872 lignes, nous sommes prêts pour :
1. Générer la version traduite en **Français**.
2. Générer la version traduite en **Arabe**.
3. Fusionner le tout pour préparer la **Dataset Globale Multilingue**.
