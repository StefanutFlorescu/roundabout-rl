# Navigarea autonoma intr-un sens giratoriu folosind Reinforcement Learning

Proiect pentru cursul **Introducere in Reinforcement Learning** 

> Vom implementa si compara mai multi algoritmi de Reinforcement Learning (Q-Learning tabular,
> Deep Q-Network cu variantele Double/Dueling si PPO) pe mediul `roundabout-v1` din Highway-Env.
> Scopul este antrenarea unui agent capabil sa intre, sa navigheze si sa iasa dintr-un sens giratoriu
> aglomerat fara sa produca accidente, mentinand o viteza rezonabila. Vom modifica mediul (densitatea
> traficului si functia de recompensa) si vom compara agentii prin rata de succes, rata de accidente si
> recompensa medie, pe baza mai multor experimente de calibrare a hiperparametrilor.

---

## 1. Mediul: `roundabout-v1` (Highway-Env)

### 1.1 Ce se intampla intr-un episod
- Masina noastra (**ego-vehicle**) porneste de pe intrarea **de sud** cu viteza de 8 m/s.
- Are o **ruta fixa, planificata automat**, spre iesirea **de nord**. Agentul **nu** alege pe unde iese;
  alege **cand** accelereaza sau franeaza si **pe ce banda** din sensul giratoriu circula (sunt 2 benzi).
- In sens sunt si alte vehicule, cu comportament de sofer simulat (modelul IDM), care merg spre destinatii aleatoare.
- Episodul dureaza **11 secunde**. Agentul ia **o decizie pe secunda** (`policy_frequency = 1`),
  deci un episod are **cel mult ~11 pasi**. Episoadele fiind scurte, antrenarea e rapida.
- Episodul se termina imediat la **coliziune** (`terminated`) sau la expirarea timpului (`truncated`).

### 1.2 `roundabout-v0` vs `roundabout-v1`
`roundabout-v1` = `roundabout-v0` + `neighbour_vehicles_connected_lanes = True`: vecinii sunt
detectati corect si pe benzile conectate (introdus in highway-env 1.12). Drumul, vehiculele si
recompensa sunt identice cu `v0`. Folosim **highway-env ≥ 1.12** (ultima versiune: 1.12.2).

In `roundabout-v1` sunt **4 alte vehicule**, asezate fix in cod: unul care intra din vest, doua in sens si unul care intra din est.
Pentru **trafic aglomerat** folosim **`roundabout-generic-v1`**, care permite configurarea razei (`roundabout_radius`),
a numarului de benzi (`roundabout_lanes`) si a numarului de vehicule (`vehicles_count`, implicit 5).
Atentie: in varianta generic durata implicita e `duration = 17` s, nu 11.

### 1.3 Observatia (starea)
Implicit `Kinematics`: o matrice **5 × 5**:

| | presence | x | y | vx | vy |
|---|---|---|---|---|---|
| ego | 1 | … | … | … | … |
| vecin 1 | 1 | … | … | … | … |
| … | | | | | |
| vecin 4 | 0/1 | … | … | … | … |

- Randul 0 este masina noastra; randurile 1–4 sunt cele mai apropiate vehicule.
- Coordonatele sunt **absolute** si **normalizate** in [-1, 1] (x, y ∈ [-100, 100] m; vx, vy ∈ [-15, 15] m/s).
- `presence = 0` inseamna „nu exista vehicul pe acest rand”.

### 1.4 Actiunile
`DiscreteMetaAction`, 5 actiuni discrete:

| Index | Actiune | Efect |
|---|---|---|
| 0 | `LANE_LEFT` | schimba pe banda din stanga |
| 1 | `IDLE` | pastreaza banda si viteza |
| 2 | `LANE_RIGHT` | schimba pe banda din dreapta |
| 3 | `FASTER` | trece la viteza tinta urmatoare |
| 4 | `SLOWER` | trece la viteza tinta anterioara |

Vitezele tinta sunt `[0, 8, 16]` m/s.

### 1.5 Recompensa originala

$$r = \text{lmap}\big(-1\cdot\text{crashed} + 0.2\cdot\frac{\text{speed\_index}}{2} - 0.05\cdot\text{lane\_change},\ [-1, 0.2] \to [0, 1]\big)\cdot \text{on\_road}$$

| Componenta | Coeficient |
|---|---|
| `collision_reward` | -1 |
| `high_speed_reward` | +0.2 (proportional cu indicele vitezei: 0, 0.5, 1) |
| `lane_change_reward` | -0.05 (la actiunile 0 si 2) |
| `normalize_reward` | True, adica recompensa e scalata in [0, 1] |

**Observatie importanta:** recompensa nu are un bonus explicit pentru iesirea din sens. Accidentul este penalizat
mai ales indirect, pentru ca **termina episodul** si agentul pierde recompensele pasilor ramasi.
De aici apare riscul de *reward hacking*: agentul poate invata sa mearga foarte incet ca sa fie in siguranta.
Calculat exact, cu normalizarea $r = (r_{brut} + 1) / 1.2$:

| Situatie (un pas) | Recompensa |
|---|---|
| 16 m/s, fara accident | 1.000 |
| 8 m/s | 0.917 |
| **sta pe loc** | **0.833** |
| accident | ~0–0.17, apoi episodul se termina |

Daca sta pe loc tot episodul, agentul pierde doar ~17% fata de condusul perfect. De aceea masuram separat
rata de succes si viteza medie si testam o recompensa modificata (sectiunea 3).

### 1.6 Ce am verificat ruland mediul

Rezultatele de mai jos sunt obtinute ruland efectiv mediul (`python explore_env.py`), nu presupuse.

**Traseul ego-vehicle** (`vehicle.lane_index`, perechi nod_start → nod_final):

```
ses → se → ex → ee → nx → nxs → nxr
```

`nxs` si `nxr` sunt iesirea de nord. Atentie: segmentul circular `nx → ne` incepe tot cu `nx`, dar e **inca in sens**,
deci iesirea se detecteaza dupa **nodul final** (`lane_index[1] in ("nxs", "nxr")`).

**Politici fixe** (aceleasi seed-uri):

| Politica | Seed 0 | Seed 2 |
|---|---|---|
| mereu `FASTER` | accident dupa 2 pasi, return 1.17 | **iese pe nord** in 11 pasi, return 11.00 |
| mereu `SLOWER` (sta pe loc) | fara accident, return **9.17**, nu iese | la fel: 9.17 |
| mereu `IDLE` | accident dupa 6 pasi, return 4.67 | la fel |

Concluzii:
- **Iesirea pe nord e posibila in 11 s** la viteza maxima, deci `duration = 11` e suficient.
- **Capcana „stau pe loc” e reala**: 9.17 din 11 posibil, fara niciun risc de accident.
- Merge repede **nu** e suficient: in multe seed-uri te lovesti in primele secunde.

**Definitia succesului:** ego-vehicle a ajuns pe iesirea de nord **si** episodul nu s-a terminat cu accident.
Am vazut un caz in care masina ajunge pe iesire si e lovita dupa aceea; acela **nu** e succes.

**Trafic dens** (`roundabout-generic-v1`):
- `vehicles_count` controleaza exact cate alte vehicule apar (verificat cu 5, 10, 15).
- Durata implicita e **17 s**, nu 11.
- Proba orientativa (doar 5 episoade, mereu `FASTER`): cu 5 vehicule 3 din 5 episoade s-au terminat cu accident,
  cu 10 si 15 vehicule 4 din 5. Pe atat de putine episoade, cifrele sunt doar un indiciu.

**Agentul cu reguli** (`RuleBasedAgent`): am testat 48 de combinatii de parametri (distanta de siguranta,
prag de timp pana la coliziune, raza) pe seed-uri de **antrenare** (0–59), nu pe cele de test.
Exista un compromis clar: variantele agresive ajung la ~50% succes, dar si la ~50% accidente.
Am pastrat varianta implicita, mai prudenta (`safe_distance=12`, `ttc_threshold=3`, `look_ahead=30`):
27% succes, 21% accidente pe cele 100 de episoade de test.

---

## 2. Agentii

| Agent | Familie | Curs | Implementare | Rol in proiect |
|---|---|---|---|---|
| `RandomAgent` | – | – | proprie | limita de jos |
| `RuleBasedAgent` | euristica | – | proprie | referinta „bun-simt” (franeaza daca e cineva aproape) |
| **Q-Learning tabular** (+ SARSA, optional) | value-based, tabular | #3, #4 | **proprie** | arata limitele tabelelor pe stari continue |
| **DQN**, Double DQN, Dueling DQN | value-based, deep | #5, #6 | **proprie (PyTorch)** | algoritmul principal |
| **PPO** (sau A2C) | policy-based / actor-critic | #7, #8 | Stable-Baselines3 | comparatie policy-based vs value-based |

### 2.1 Q-Learning tabular: discretizarea starii
Observatia e continua, asa ca pentru tabel o reducem la cateva variabile discrete, de exemplu:
- indicele vitezei proprii: {0, 1, 2};
- banda curenta: {interioara, exterioara};
- faza traseului: {apropiere, in sens, iesire} (din pozitia x, y);
- distanta pana la cel mai apropiat vehicul relevant: {aproape, mediu, departe};
- (optional) vehiculul apropiat se apropie sau se indeparteaza?

Rezulta un spatiu de ordinul sutelor de stari × 5 actiuni, deci un tabel mic si usor de invatat.

### 2.2 DQN
- Intrarea: observatia 5×5 aplatizata (25 de valori).
- Retea MLP: 25 → 256 → 256 → 5 (cate o valoare Q pentru fiecare actiune).
- Replay buffer, target network, ε-greedy cu decay.
- Variante: **Double DQN** (corecteaza supraestimarea) si **Dueling DQN** (separa V(s) si A(s, a)).

### 2.3 PPO
- `stable_baselines3.PPO("MlpPolicy", env, ...)`.
- Hiperparametrii de baza: `learning_rate`, `n_steps`, `batch_size`, `gamma`, `clip_range`, `ent_coef`.

---

## 3. Modificari aduse mediului

1. **Densitatea traficului:** `roundabout-generic-v1` cu `vehicles_count` ∈ {5, 10, 15}.
2. **Reward shaping:**
   - penalizare mai mare pentru coliziune;
   - bonus la terminarea traseului (ego-vehicle a ajuns pe iesirea de nord);
   - penalizare pentru viteza 0 (contra strategiei „stau pe loc, deci nu ma lovesc”).
3. (Optional) **Observatie alternativa:** `OccupancyGrid` in loc de `Kinematics`.
4. (Optional) **Curriculum:** antrenare intai cu trafic rar, apoi cu trafic dens.

Fiecare modificare se compara cu versiunea originala (ablatie).

---

## 4. Metrici si protocol de evaluare

| Metrica | Definitie |
|---|---|
| Recompensa medie / episod | suma recompenselor, mediata pe episoadele de evaluare |
| **Rata de accidente** | % episoade terminate prin coliziune |
| **Rata de succes** | % episoade in care ego-vehicle a iesit pe iesirea de nord fara coliziune |
| Viteza medie | m/s, ca sa depistam agentii „prea prudenti” |
| Lungimea episodului | pasi pana la final |

Protocol:
- fiecare configuratie se antreneaza pe **≥ 3 seed-uri**;
- evaluarea se face pe **100 de episoade**, cu politica **greedy** (fara explorare) si seed-uri de test separate de cele de antrenare;
- curbele de invatare se raporteaza ca **medie ± deviatie standard** pe seed-uri;
- toti agentii folosesc **acelasi** script de evaluare (`evaluate.py`).

---

## 5. Instalare

Recomandat: Python 3.10 sau 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q          # trebuie sa treaca toate testele
```

---

## 6. Rulare

### Ce exista deja (partea comuna)

| Fisier | Ce face |
|---|---|
| `env_config.py` | `make_env(...)`: singurul mod de a crea mediul; adauga in `info`: `exited`, `success`, `crashed`, `mean_speed`; recompensa modificata (`reward="shaped"`) |
| `agents/base.py` | interfata comuna: `act(obs, deterministic=True) -> int`, `reset()`, `name` |
| `agents/baselines.py` | `RandomAgent`, `RuleBasedAgent` |
| `evaluate.py` | evaluarea comuna (aceleasi 100 de seed-uri de test pentru toti) |
| `utils/logger.py` | `TrainingLogger`: CSV cu un rand per episod de antrenare |
| `record_video.py` | inregistreaza episoade `.mp4` in `videos/` |
| `explore_env.py` | explorarea mediului (config, observatie, trasee, capcana „stau pe loc”) |
| `tests/test_env.py` | teste pentru toate cele de mai sus |

```bash
python explore_env.py                  # ce stim despre mediu
python explore_env.py --render         # aceleasi episoade, intr-o fereastra
python evaluate.py --agent random      # baseline aleator
python evaluate.py --agent rule        # baseline cu reguli
python evaluate.py --agent rule --variant dense --vehicles-count 10
python evaluate.py --agent rule --reward shaped
python record_video.py --agent rule --episodes 3
```

### Testare pas cu pas (ce trebuie sa vezi)

Din folderul repo-ului, cu mediul virtual activ (`source .venv/bin/activate`):

1. **Testele automate** (~3 s):
   ```bash
   pytest -q
   ```
   Trebuie sa vezi `11 passed`.

2. **Explorarea mediului:**
   ```bash
   python explore_env.py
   python explore_env.py --render      # aceleasi episoade, intr-o fereastra
   ```
   Trebuie sa vezi config-ul, observatia 5×5, iar la „mereu SLOWER” `return= 9.17` (tabelul din sectiunea 1.6).

3. **Evaluarea agentilor de referinta** (~12 s fiecare):
   ```bash
   python evaluate.py --agent random
   python evaluate.py --agent rule
   ```
   Trebuie sa obtii exact cifrele din sectiunea 7 (seed-urile de test sunt fixe). Rezultatele se salveaza in
   `results/eval_<agent>_<varianta>.csv` (un rand per episod) si `.json` (rezumatul).

4. **Agentul intr-o fereastra:**
   ```bash
   python evaluate.py --agent rule --episodes 3 --render
   ```

5. **Video:**
   ```bash
   python record_video.py --agent rule --episodes 3
   ```
   Fisierele `.mp4` apar in `videos/rule-based/` (folderul `videos/` nu se pune pe git).

### Cum adaugi un agent nou

1. Clasa ta mosteneste `agents.base.Agent` si implementeaza `act(obs, deterministic=True)`.
2. Creezi mediul doar cu `make_env(...)` si loghezi antrenarea cu `TrainingLogger`.
3. Il adaugi in dictionarul `AGENTS` din `evaluate.py`, ex. `"dqn": lambda args: DQNAgent.load(args.checkpoint)`.
4. `python evaluate.py --agent dqn --checkpoint results/dqn_seed0.pt`

### Ce urmeaza (dupa implementare)

```bash
python train.py --agent qlearning --seed 0
python train.py --agent dqn --variant double --seed 0
python train.py --agent ppo --seed 0
```

---

## 7. Rezultate

*(se completeaza la final)*

| Agent | Recompensa medie | Rata de accidente | Rata de succes | Viteza medie |
|---|---|---|---|---|
| Random | 7.56 ± 3.39 | 35% | 24% | 7.9 m/s |
| Rule-based | 9.42 ± 1.39 | 21% | 27% | 7.4 m/s |
| Q-Learning | | | | |
| DQN | | | | |
| Double/Dueling DQN | | | | |
| PPO | | | | |

---

## 8. Echipa

| Membru | Responsabilitate principala |
|---|---|
| | Mediu + evaluare + baseline-uri |
| | Q-Learning tabular |
| | DQN + variante |
| | PPO + experimente |
| | Grafice, video, prezentare |

---

## 9. Bibliografie

- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, ed. 2.
- E. Leurent, *An Environment for Autonomous Driving Decision-Making* (Highway-Env), https://github.com/Farama-Foundation/HighwayEnv
- V. Mnih et al., *Human-level control through deep reinforcement learning* (DQN), Nature 2015.
- H. van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*, 2016.
- Z. Wang et al., *Dueling Network Architectures for Deep RL*, 2016.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Stable-Baselines3: https://stable-baselines3.readthedocs.io
