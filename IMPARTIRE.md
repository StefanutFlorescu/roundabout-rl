# Impartirea task-urilor (echipa de 3)

Fiecare membru are **un algoritm al lui** + **o responsabilitate comuna**. Astfel fiecare poate explica la prezentare o parte de la cap la coada.

| Persoana | Algoritmul lui | Responsabilitatea comuna | Faze din `TASKS.md` |
|---|---|---|---|
| **A** | Q-Learning (+ SARSA, optional) | **Mediul si evaluarea**: `make_env`, `evaluate.py`, logarea, baseline-urile Random si Rule-based, wrapper-ul cu recompensa modificata | 1, 2, 3, 6 (recompensa) |
| **B** | DQN, Double, Dueling | **Experimentele**: grid search, rularile pe mai multe seed-uri, tabelul cu toate rularile | 4, 7 |
| **C** | PPO (+ A2C, optional) | **Rezultatele si prezentarea**: trafic dens, grafice, GIF-uri, documentatie, slide-uri | 5, 6 (trafic), 8, 9 |

---

## Ordinea in timp

1. **Primele 2-3 zile: A e pe drumul critic.** Ceilalti au nevoie de `make_env` si `evaluate.py` inainte sa scrie algoritmii. Intre timp, B si C citesc capitolele 5-8 din prezentare si isi pregatesc scheletul de cod.
2. **Dupa ce infrastructura e gata, fiecare lucreaza in paralel pe algoritmul lui.** Q-Learning e cel mai mic, asa ca A termina primul si trece la wrapper-ul de recompensa.
3. **Experimentele:** B le coordoneaza, dar fiecare isi ruleaza propriul algoritm pe >= 3 seed-uri, cu aceleasi setari de evaluare.
4. **La final, C strange rezultatele** in grafice si slide-uri. Fiecare isi scrie singur partea de documentatie despre algoritmul lui.

---

## Reguli ca sa nu va incurcati

- **Un singur `evaluate.py`**, folosit de toti. Doar A il modifica.
- **O ramura git pentru fiecare.** Faceti merge in `main` doar ce ruleaza.
- **Aceleasi seed-uri de test** (ex. 1000-1099) pentru toti agentii.
- Inainte de prezentare, **fiecare trebuie sa poata explica si algoritmii celorlalti** la nivel de baza (ce rezolva, formula principala).

---

## De ce asa

Incarcarea e echilibrata:
- **A:** Q-Learning e usor, dar A preia infrastructura.
- **B:** DQN e cel mai greu de implementat de la zero, deci B are doar experimentele in plus.
- **C:** PPO vine gata din Stable-Baselines3, asa ca C preia rezultatele si prezentarea.

---

## Membrii

| Rol | Nume |
|---|---|
| A | |
| B | |
| C | |
