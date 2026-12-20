# TASKS: Proiect RL `roundabout-v1`

Legendă: `[ ]` de făcut · `[~]` în lucru · `[x]` gata · **@nume** = cine se ocupă

> Ordinea contează: fazele 0–2 trebuie terminate **înainte** de algoritmi, altfel fiecare agent
> va fi evaluat altfel și comparația nu mai are valoare.
>
> **Termen final:** prezentarea din ultima săptămână a semestrului I (verificați data exactă în lista de echipe).
> Calendarul de mai jos pornește de la 21 decembrie 2026; ajustați-l după data prezentării.

---

## Faza 0: Organizare (ziua 1)

- [ ] Echipa e completă (3–5 persoane) și înscrisă în listă cu tema `roundabout-v1`. **@**
- [ ] Repository Git comun (GitHub), toți membrii au acces. **@**
- [ ] Împărțirea rolurilor (vezi secțiunea „Împărțire” de la final). **@toți**
- [ ] Fiecare membru citește `../prezentare/` capitolele 01–05 (minim) înainte de faza 3. **@toți**

## Faza 1: Mediul și explorarea lui (zilele 1–3)

- [ ] `requirements.txt` + `venv`; verificat `pip show highway-env` ≥ 1.12. **@**
- [ ] Rulat `roundabout-v1` cu `render_mode="human"` și acțiuni aleatoare: vedeți cum arată. **@toți**
- [ ] Notebook `01_explorare_mediu.ipynb`: **@**
  - [ ] afișează `env.config` complet;
  - [ ] printează `obs` (5×5) la câțiva pași și explică fiecare coloană;
  - [ ] printează `env.unwrapped.vehicle.lane_index` pe parcursul unui episod (pentru detectarea „succesului”);
  - [ ] confirmă: câți pași are un episod, ce valori ia recompensa, ce e în `info`.
- [ ] Decis: cum detectăm **succesul**, adică ego-vehicle a ajuns pe ieșirea de nord fără coliziune. Propunere: `vehicle.lane_index[1] in ("nxs", "nxr")`. Atenție: segmentul circular `("nx", "ne", ·)` e încă în sens, deci nu verificați doar prefixul `"nx"`. **@**
- [ ] Verificat că, mergând cu 16 m/s, ego-vehicle **chiar poate** ajunge pe ieșirea de nord în cele 11 s (altfel creștem `duration`). **@**
- [ ] `env_config.py`: o funcție `make_env(variant, seed, **overrides)` folosită de **toți** agenții. **@**

**Gata când:** oricine poate rula `make_env("v1")` și înțelege ce înseamnă observația, acțiunile și recompensa.

## Faza 2: Infrastructura comună (zilele 3–5)

- [ ] `evaluate.py`: primește un agent cu metoda `act(obs) -> action` și rulează N episoade cu seed-uri fixe de test. Raportează: **@**
  - recompensa medie ± std, rata de accidente, rata de succes, viteza medie, lungimea episodului.
- [ ] Logare în CSV la antrenare (episod, pas global, recompensă, crash, succes, ε / loss). **@**
- [ ] `agents/baselines.py`: **@**
  - [ ] `RandomAgent`;
  - [ ] `RuleBasedAgent` (ex.: `SLOWER` dacă un vecin e la < X m în față, altfel `FASTER`/`IDLE`).
- [ ] Evaluat ambele baseline-uri pe 100 de episoade și rezultatele salvate. **@**
- [ ] Script de înregistrare video/GIF pentru un agent (`gymnasium.wrappers.RecordVideo`). **@**

**Gata când:** avem primul rând din tabelul de rezultate (Random, Rule-based).

## Faza 3: Algoritmul 1, Q-Learning tabular (Cursurile #3, #4)

- [ ] Funcție `discretize(obs) -> tuple` (viteză, bandă, fază, distanța față de vecin). **@**
- [ ] Q-table ca `defaultdict(lambda: np.zeros(5))`. **@**
- [ ] Update Q-Learning: `Q[s][a] += α (r + γ max Q[s'] − Q[s][a])`, cu `Q[s'] = 0` dacă e stare terminală. **@**
- [ ] ε-greedy cu decay exponențial (`ε ← max(ε_min, ε · decay)` după fiecare episod). **@**
- [ ] (Bonus) SARSA în același fișier, pentru comparația on-policy vs off-policy. **@**
- [ ] Antrenare pe 3 seed-uri, curbe de învățare. **@**
- [ ] Numărat câte stări distincte a vizitat agentul (argument pentru prezentare: de ce nu ajunge tabelul). **@**

## Faza 4: Algoritmul 2, DQN + variante (Cursurile #5, #6)

- [ ] `QNetwork` (MLP 25 → 256 → 256 → 5) în PyTorch. **@**
- [ ] `ReplayBuffer` (deque, sample aleator de batch-uri). **@**
- [ ] Bucla DQN: warm-up, ε-greedy, sample batch, target `r + γ(1−done) max Q_target(s')`, loss MSE/Huber, backprop. **@**
- [ ] Target network: copiere la fiecare `T` pași (sau soft update cu τ). **@**
- [ ] **Double DQN:** acțiunea aleasă cu rețeaua online, evaluată cu target-ul. **@**
- [ ] **Dueling DQN:** două capete V(s) și A(s,a), `Q = V + A − mean(A)`. **@**
- [ ] (Bonus) Prioritized Experience Replay. **@**
- [ ] Salvare/încărcare checkpoint (`torch.save`). **@**
- [ ] Antrenare pe 3 seed-uri pentru fiecare variantă (DQN, Double, Dueling). **@**

## Faza 5: Algoritmul 3, PPO (Cursurile #7, #8)

- [ ] PPO cu Stable-Baselines3 pe `make_env("v1")` (`MlpPolicy`). **@**
- [ ] Callback care loghează aceleași metrici ca în faza 2. **@**
- [ ] Antrenare pe 3 seed-uri. **@**
- [ ] (Bonus) A2C din SB3 sau REINFORCE propriu, ca al 4-lea algoritm. **@**
- [ ] Toți membrii pot explica: ce e actorul, ce e criticul, ce face clipping-ul. **@toți**

## Faza 6: Modificarea mediului (cerință obligatorie!)

- [ ] **Trafic aglomerat:** `roundabout-generic-v1` cu `vehicles_count` ∈ {5, 10, 15}. **@**
- [ ] **Reward shaping**, ca wrapper `gymnasium.Wrapper` în `env_config.py`: **@**
  - [ ] penalizare mai mare la coliziune;
  - [ ] bonus la ieșirea pe nord;
  - [ ] penalizare la viteză 0 (anti-„stau pe loc”).
- [ ] Verificat: cu recompensa originală, agentul învață să meargă prea încet? (reward hacking, Cursul #9) **@**
- [ ] (Opțional) Observație `OccupancyGrid` pentru DQN. **@**
- [ ] (Opțional) Curriculum: trafic rar, apoi trafic dens. **@**

## Faza 7: Experimente și calibrare

- [ ] Grid search pentru Q-Learning: `α ∈ {0.05, 0.1, 0.3}`, `γ ∈ {0.8, 0.9, 0.99}`, `ε_decay ∈ {0.99, 0.995, 0.999}`. **@**
- [ ] Grid search pentru DQN: `lr ∈ {1e-4, 5e-4, 1e-3}`, `target_update ∈ {50, 200, 1000}`, `buffer ∈ {5k, 20k}`, `batch ∈ {32, 64}`. **@**
- [ ] PPO: `lr`, `n_steps`, `clip_range ∈ {0.1, 0.2, 0.3}`, `ent_coef`. **@**
- [ ] Toate configurațiile finale pe **≥ 3 seed-uri**. **@**
- [ ] Comparația finală, toți agenții pe **același** set de 100 de episoade de test: **@**
  - [ ] pe `roundabout-v1` original;
  - [ ] pe trafic dens;
  - [ ] cu recompensa originală vs. cea modificată.
- [ ] Tabel cu toate rulările (configurație → rezultat) pentru documentație. **@**

## Faza 8: Rezultate vizuale

- [ ] Curbe de învățare: recompensă vs. pași, medie ± std, toți agenții pe același grafic. **@**
- [ ] Bar chart: rata de succes / accidente per agent. **@**
- [ ] Grafic de sensibilitate la hiperparametri (ex.: γ sau lr). **@**
- [ ] GIF-uri: Random (accident), Q-Learning, DQN, PPO (trec curat). **@**
- [ ] Completat tabelul din `README.md` §9. **@**

## Faza 9: Documentație și prezentare

- [ ] Documentație scurtă și clară (10–15 pagini maxim; profesorul **nu** vrea 30–40). **@**
  - [ ] mediul ca MDP: stări, acțiuni, recompensă, γ, episod;
  - [ ] fiecare algoritm: idee, pseudocod, hiperparametri aleși și de ce;
  - [ ] experimente și rezultate; ce n-a mers și ce am învățat.
- [ ] Slide-uri care arată **parcursul de la idee la rezultate**: **@**
  1. Problema și mediul (+ GIF cu agentul random)
  2. Formularea ca MDP
  3. Baseline-uri
  4. Q-Learning: rezultate + de ce nu ajunge
  5. DQN și variante
  6. PPO
  7. Modificările mediului (trafic, recompensă, reward hacking)
  8. Comparația finală (tabel + grafice)
  9. Concluzii, limitări, ce am face mai departe
  10. Demo video
- [ ] Repetiție: fiecare membru prezintă partea lui și poate răspunde la întrebări de bază pe **orice** algoritm. **@toți**
- [ ] Întrebări probabile la care trebuie să știți răspunsul: **@toți**
  - De ce ați ales γ = …? Ce se întâmplă dacă γ = 0?
  - Ce e diferența dintre Q-Learning și SARSA?
  - De ce DQN are nevoie de replay buffer și target network?
  - Ce rezolvă Double DQN?
  - Ce face clipping-ul din PPO?
  - E problema voastră un MDP? Observația e Markov?
  - Ați folosit AI? Cum? (răspuns onest, Cursul #1)

---

## Împărțire sugerată (5 persoane)

| Persoană | Faze |
|---|---|
| A | 1, 2 (mediu, evaluare, baseline-uri), 6 (wrapper recompensă) |
| B | 3 (Q-Learning / SARSA) + grid search-ul lui |
| C | 4 (DQN, Double, Dueling) + grid search-ul lui |
| D | 5 (PPO / A2C) + 6 (trafic dens) |
| E | 8, 9 (grafice, video, documentație, slide-uri) + ajută la 7 |

La 3 persoane: A+E, B+D (Q-Learning + PPO), C.

## Calendar orientativ

| Perioada | Ce trebuie să fie gata |
|---|---|
| 21–24 dec | Faza 0, 1, 2 |
| 25 dec – 3 ian | Faza 3, 4, 5 (în paralel, pe infrastructura comună) |
| 4–8 ian | Faza 6, 7 |
| 9–11 ian | Faza 8 |
| 12 ian → prezentare | Faza 9, repetiții |
