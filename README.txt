CITS — Combined Infrastructure Threat Score System
====================================================

WHAT IS IT?
-----------
CITS is a Python Flask web application that detects cyber attacks and
flood threats simultaneously using two independent ML models, then fuses
both signals into a single unified threat score (CITS) with a Cyber Threat
Level (CTL) classification from 0 (Normal) to 4 (Emergency).


DATASETS USED
-------------
1. IoT-23 Network Traffic Dataset (Kaggle)
   - Source: https://www.kaggle.com/datasets/agungpambudi/network-malware-detection-connection-analysis
   - File: iot23_data.csv
   - Description: Labeled IoT network flows with benign and attack traffic.

2. Kerala Flood Dataset (Kaggle)
   - Source: https://www.kaggle.com/datasets/nareshbhat/kerala-flood-prediction-dataset
   - File: flood_data.csv
   - Description: Monthly rainfall data for Kerala (1901–2018) labelled YES/NO for flood years.


HOW TO RUN LOCALLY
------------------
1. Install Python 3.9+
2. Place iot23_data.csv and flood_data.csv in the project folder.
3. Install dependencies:
      pip install -r requirements.txt
4. Start the server:
      python app.py
5. Open your browser at:
      http://localhost:5000


HOW TO ADD REAL CSV FILES
--------------------------
Drop your CSV files directly into the project root folder.
The app accepts both:
  - iot23_data.csv   OR  iot23_data.csv.csv
  - flood_data.csv   OR  flood_data.csv.csv

The app auto-detects which columns to use. On startup it prints
DATA MODE: REAL, SEMI-REAL, or SYNTHETIC depending on what loaded.


SCENARIOS
---------
Normal Background   — Benign network traffic + safe weather. CITS stays low.
Network Flood Ping  — Simulated cyber attack traffic. Attack score spikes.
Flood Rising        — High rainfall / water level data. Flood score spikes.
Cross Threat        — Both attack AND flood active simultaneously. Highest CITS.
Borderline Noise    — Slightly elevated signals, tests sensitivity near thresholds.


CITS FORMULA
------------
adj_attack = attack_score × attack_confidence
adj_flood  = flood_score  × (1 − flood_uncertainty)
persistence_factor = recent_high_windows / 6

CITS = 0.45 × adj_attack
     + 0.45 × adj_flood
     + 0.10 × persistence_factor

Where:
  flood_uncertainty = 1 − |flood_score − 0.5| × 2


CTL LEVELS
----------
CTL 0 — NORMAL       (CITS < threshold, no individual spikes)
CTL 1 — FLOOD THREAT  (flood_score >= 0.80)
CTL 2 — CYBER THREAT  (attack_score >= 0.85)
CTL 3 — CROSS THREAT  (attack_score >= 0.85 AND flood_score >= 0.60)
CTL 4 — EMERGENCY     (CITS >= 0.85)


DEPLOYMENT (Heroku / Render)
-----------------------------
The Procfile is already configured:
  web: gunicorn app:app --bind 0.0.0.0:$PORT

Set the PORT environment variable in your hosting platform.
