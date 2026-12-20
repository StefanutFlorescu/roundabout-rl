# TASKS: Proiect RL `roundabout-v1`

Legenda: `[ ]` de facut · `[~]` in lucru · `[x]` gata · **@nume** = cine se ocupa

> Ordinea conteaza: fazele 0–2 trebuie terminate **inainte** de algoritmi, altfel fiecare agent
> va fi evaluat altfel si comparatia nu mai are valoare.
>
> **Termen final:** prezentarea din ultima saptamana a semestrului I (verificati data exacta in lista de echipe).
> Calendarul de mai jos porneste de la 21 decembrie 2026; ajustati-l dupa data prezentarii.

---

## Faza 0: Organizare (ziua 1)

- [ ] Echipa e completa (3–5 persoane) si inscrisa in lista cu tema `roundabout-v1`. **@**
- [ ] Repository Git comun (GitHub), toti membrii au acces. **@**
- [ ] Impartirea rolurilor (vezi sectiunea „Impartire” de la final). **@toti**
- [ ] Fiecare membru citeste `../prezentare/` capitolele 01–05 (minim) inainte de faza 3. **@toti**

## Faza 1: Mediul si explorarea lui (zilele 1–3)

- [ ] `requirements.txt` + `venv`; verificat `pip show highway-env` ≥ 1.12. **@**
- [ ] Rulat `roundabout-v1` cu `render_mode="human"` si actiuni aleatoare: vedeti cum arata. **@toti**
- [ ] Notebook `01_explorare_mediu.ipynb`: **@**
  - [ ] afiseaza `env.config` complet;
  - [ ] printeaza `obs` (5×5) la cativa pasi si explica fiecare coloana;
  - [ ] printeaza `env.unwrapped.vehicle.lane_index` pe parcursul unui episod (pentru detectarea „succesului”);
  - [ ] confirma: cati pasi are un episod, ce valori ia recompensa, ce e in `info`.
- [ ] Decis: cum detectam **succesul**, adica ego-vehicle a ajuns pe iesirea de nord fara coliziune. Propunere: `vehicle.lane_index[1] in ("nxs", "nxr")`. Atentie: segmentul circular `("nx", "ne", ·)` e inca in sens, deci nu verificati doar prefixul `"nx"`. **@**
- [ ] Verificat ca, mergand cu 16 m/s, ego-vehicle **chiar poate** ajunge pe iesirea de nord in cele 11 s (altfel crestem `duration`). **@**
- [ ] `env_config.py`: o functie `make_env(variant, seed, **overrides)` folosita de **toti** agentii. **@**

**Gata cand:** oricine poate rula `make_env("v1")` si intelege ce inseamna observatia, actiunile si recompensa.

## Faza 2: Infrastructura comuna (zilele 3–5)

- [ ] `evaluate.py`: primeste un agent cu metoda `act(obs) -> action` si ruleaza N episoade cu seed-uri fixe de test. Raporteaza: **@**
  - recompensa medie ± std, rata de accidente, rata de succes, viteza medie, lungimea episodului.
- [ ] Logare in CSV la antrenare (episod, pas global, recompensa, crash, succes, ε / loss). **@**
- [ ] `agents/baselines.py`: **@**
  - [ ] `RandomAgent`;
  - [ ] `RuleBasedAgent` (ex.: `SLOWER` daca un vecin e la < X m in fata, altfel `FASTER`/`IDLE`).
- [ ] Evaluat ambele baseline-uri pe 100 de episoade si rezultatele salvate. **@**
- [ ] Script de inregistrare video/GIF pentru un agent (`gymnasium.wrappers.RecordVideo`). **@**

**Gata cand:** avem primul rand din tabelul de rezultate (Random, Rule-based).

## Faza 3: Algoritmul 1, Q-Learning tabular (Cursurile #3, #4)

- [ ] Functie `discretize(obs) -> tuple` (viteza, banda, faza, distanta fata de vecin). **@**
- [ ] Q-table ca `defaultdict(lambda: np.zeros(5))`. **@**
- [ ] Update Q-Learning: `Q[s][a] += α (r + γ max Q[s'] − Q[s][a])`, cu `Q[s'] = 0` daca e stare terminala. **@**
- [ ] ε-greedy cu decay exponential (`ε ← max(ε_min, ε · decay)` dupa fiecare episod). **@**
- [ ] (Bonus) SARSA in acelasi fisier, pentru comparatia on-policy vs off-policy. **@**
- [ ] Antrenare pe 3 seed-uri, curbe de invatare. **@**
- [ ] Numarat cate stari distincte a vizitat agentul (argument pentru prezentare: de ce nu ajunge tabelul). **@**

## Faza 4: Algoritmul 2, DQN + variante (Cursurile #5, #6)

- [ ] `QNetwork` (MLP 25 → 256 → 256 → 5) in PyTorch. **@**
- [ ] `ReplayBuffer` (deque, sample aleator de batch-uri). **@**
- [ ] Bucla DQN: warm-up, ε-greedy, sample batch, target `r + γ(1−done) max Q_target(s')`, loss MSE/Huber, backprop. **@**
- [ ] Target network: copiere la fiecare `T` pasi (sau soft update cu τ). **@**
- [ ] **Double DQN:** actiunea aleasa cu reteaua online, evaluata cu target-ul. **@**
- [ ] **Dueling DQN:** doua capete V(s) si A(s,a), `Q = V + A − mean(A)`. **@**
- [ ] (Bonus) Prioritized Experience Replay. **@**
- [ ] Salvare/incarcare checkpoint (`torch.save`). **@**
- [ ] Antrenare pe 3 seed-uri pentru fiecare varianta (DQN, Double, Dueling). **@**

## Faza 5: Algoritmul 3, PPO (Cursurile #7, #8)

- [ ] PPO cu Stable-Baselines3 pe `make_env("v1")` (`MlpPolicy`). **@**
- [ ] Callback care logheaza aceleasi metrici ca in faza 2. **@**
- [ ] Antrenare pe 3 seed-uri. **@**
- [ ] (Bonus) A2C din SB3 sau REINFORCE propriu, ca al 4-lea algoritm. **@**
- [ ] Toti membrii pot explica: ce e actorul, ce e criticul, ce face clipping-ul. **@toti**

## Faza 6: Modificarea mediului (cerinta obligatorie!)

- [ ] **Trafic aglomerat:** `roundabout-generic-v1` cu `vehicles_count` ∈ {5, 10, 15}. **@**
- [ ] **Reward shaping**, ca wrapper `gymnasium.Wrapper` in `env_config.py`: **@**
  - [ ] penalizare mai mare la coliziune;
  - [ ] bonus la iesirea pe nord;
  - [ ] penalizare la viteza 0 (anti-„stau pe loc”).
- [ ] Verificat: cu recompensa originala, agentul invata sa mearga prea incet? (reward hacking, Cursul #9) **@**
- [ ] (Optional) Observatie `OccupancyGrid` pentru DQN. **@**
- [ ] (Optional) Curriculum: trafic rar, apoi trafic dens. **@**

## Faza 7: Experimente si calibrare

- [ ] Grid search pentru Q-Learning: `α ∈ {0.05, 0.1, 0.3}`, `γ ∈ {0.8, 0.9, 0.99}`, `ε_decay ∈ {0.99, 0.995, 0.999}`. **@**
- [ ] Grid search pentru DQN: `lr ∈ {1e-4, 5e-4, 1e-3}`, `target_update ∈ {50, 200, 1000}`, `buffer ∈ {5k, 20k}`, `batch ∈ {32, 64}`. **@**
- [ ] PPO: `lr`, `n_steps`, `clip_range ∈ {0.1, 0.2, 0.3}`, `ent_coef`. **@**
- [ ] Toate configuratiile finale pe **≥ 3 seed-uri**. **@**
- [ ] Comparatia finala, toti agentii pe **acelasi** set de 100 de episoade de test: **@**
  - [ ] pe `roundabout-v1` original;
  - [ ] pe trafic dens;
  - [ ] cu recompensa originala vs. cea modificata.
- [ ] Tabel cu toate rularile (configuratie → rezultat) pentru documentatie. **@**

## Faza 8: Rezultate vizuale

- [ ] Curbe de invatare: recompensa vs. pasi, medie ± std, toti agentii pe acelasi grafic. **@**
- [ ] Bar chart: rata de succes / accidente per agent. **@**
- [ ] Grafic de sensibilitate la hiperparametri (ex.: γ sau lr). **@**
- [ ] GIF-uri: Random (accident), Q-Learning, DQN, PPO (trec curat). **@**
- [ ] Completat tabelul din `README.md` §9. **@**

## Faza 9: Documentatie si prezentare

- [ ] Documentatie scurta si clara (10–15 pagini maxim; profesorul **nu** vrea 30–40). **@**
  - [ ] mediul ca MDP: stari, actiuni, recompensa, γ, episod;
  - [ ] fiecare algoritm: idee, pseudocod, hiperparametri alesi si de ce;
  - [ ] experimente si rezultate; ce n-a mers si ce am invatat.
- [ ] Slide-uri care arata **parcursul de la idee la rezultate**: **@**
  1. Problema si mediul (+ GIF cu agentul random)
  2. Formularea ca MDP
  3. Baseline-uri
  4. Q-Learning: rezultate + de ce nu ajunge
  5. DQN si variante
  6. PPO
  7. Modificarile mediului (trafic, recompensa, reward hacking)
  8. Comparatia finala (tabel + grafice)
  9. Concluzii, limitari, ce am face mai departe
  10. Demo video
- [ ] Repetitie: fiecare membru prezinta partea lui si poate raspunde la intrebari de baza pe **orice** algoritm. **@toti**
- [ ] Intrebari probabile la care trebuie sa stiti raspunsul: **@toti**
  - De ce ati ales γ = …? Ce se intampla daca γ = 0?
  - Ce e diferenta dintre Q-Learning si SARSA?
  - De ce DQN are nevoie de replay buffer si target network?
  - Ce rezolva Double DQN?
  - Ce face clipping-ul din PPO?
  - E problema voastra un MDP? Observatia e Markov?
  - Ati folosit AI? Cum? (raspuns onest, Cursul #1)

---

## Impartire sugerata (5 persoane)

| Persoana | Faze |
|---|---|
| A | 1, 2 (mediu, evaluare, baseline-uri), 6 (wrapper recompensa) |
| B | 3 (Q-Learning / SARSA) + grid search-ul lui |
| C | 4 (DQN, Double, Dueling) + grid search-ul lui |
| D | 5 (PPO / A2C) + 6 (trafic dens) |
| E | 8, 9 (grafice, video, documentatie, slide-uri) + ajuta la 7 |

La 3 persoane: A+E, B+D (Q-Learning + PPO), C.

## Calendar orientativ

| Perioada | Ce trebuie sa fie gata |
|---|---|
| 21–24 dec | Faza 0, 1, 2 |
| 25 dec – 3 ian | Faza 3, 4, 5 (in paralel, pe infrastructura comuna) |
| 4–8 ian | Faza 6, 7 |
| 9–11 ian | Faza 8 |
| 12 ian → prezentare | Faza 9, repetitii |
