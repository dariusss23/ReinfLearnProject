# Direcție proiect — împărțirea taskurilor

## Darius (Agent, `agent.py`)


1. Alege algoritmul (PPO cu mască de acțiuni, ca propunere).
2. Scrie rețelele: politică și valoare, cu masca aplicată înainte de softmax.
3. Scrie bufferul de experiență și calculul avantajului.
4. Scrie `act()` și `update()`, apoi `save()` și `load()`.
5. Testează pe date inventate, fără să aștepte ceilalți.

## Aris (Antrenare, `train_agent.py`)

1. Citește exemplele din `CybORG/Evaluation/training_example/` (`TrainingSB3.py`, `TrainingRay.py`).
2. Creează mediul: `BlueEnterpriseWrapper`, cu 5 agenți blue.
3. Face padding la 210 și masca de acțiuni.
4. Scrie bucla: cere acțiuni de la agent, le trimite în mediu, strânge experiența într-un `batch`.
5. Apelează `agent.update(batch)` și salvează modelul la intervale.

## Monica (Evaluare, `evaluate_agent.py`)

1. Rulează `CybORG/Evaluation/evaluation.py` cu un agent simplu și vede ce iese.
2. Scrie baseline-urile: SleepAgent și random.
3. Rulează evaluarea (500 de pași, 100 de episoade) și salvează scorurile în `results/`.
4. Adaptează scriptul ca să încarce `best.pt` și să testeze agentul vostru.
