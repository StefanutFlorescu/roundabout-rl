# Navigarea autonomă într-un sens giratoriu folosind Reinforcement Learning

Proiect pentru cursul **Introducere în Reinforcement Learning** (FMI, Universitatea din București, 2026–2027, Sem. I).

> Vom implementa și compara mai mulți algoritmi de Reinforcement Learning (Q-Learning tabular,
> Deep Q-Network cu variantele Double/Dueling și PPO) pe mediul `roundabout-v1` din Highway-Env.
> Scopul este antrenarea unui agent capabil să intre, să navigheze și să iasă dintr-un sens giratoriu
> aglomerat fără să producă accidente, menținând o viteză rezonabilă. Vom modifica mediul (densitatea
> traficului și funcția de recompensă) și vom compara agenții prin rata de succes, rata de accidente și
> recompensa medie, pe baza mai multor experimente de calibrare a hiperparametrilor.

---

## 1. Cerințele proiectului (din Cursul #1)

| Cerință | Cum o acoperim |
|---|---|
| Alegerea unei teme | Conducere autonomă într-un sens giratoriu (`roundabout-v1`) |
| Implementarea sau **editarea** unui mediu existent | Trafic mai dens, recompensă modificată (reward shaping), eventual altă observație |
| **Minim 3 algoritmi**, comparați în același mediu | Q-Learning tabular, DQN (+ Double/Dueling), PPO, plus baseline-uri |
| Experimente multiple pentru calibrare | Grid search pe hiperparametri, 3+ seed-uri per configurație |
| Evidențierea rezultatelor | Curbe de învățare, tabel comparativ, GIF-uri/video |
| Documentare + prezentare în echipă | Slide-uri care arată drumul de la idee la rezultate |

Echipă: 3–5 persoane. Nota finală = 100% nota proiectului. Prezentarea are loc în ultima săptămână a semestrului.

---

## 2. Mediul: `roundabout-v1` (Highway-Env)

### 2.1 Ce se întâmplă într-un episod
- Mașina noastră (**ego-vehicle**) pornește de pe intrarea **de sud** cu viteza de 8 m/s.
- Are o **rută fixă, planificată automat**, spre ieșirea **de nord**. Agentul **nu** alege pe unde iese;
  alege **când** accelerează sau frânează și **pe ce bandă** din sensul giratoriu circulă (sunt 2 benzi).
- În sens sunt și alte vehicule, cu comportament de șofer simulat (modelul IDM), care merg spre destinații aleatoare.
- Episodul durează **11 secunde**. Agentul ia **o decizie pe secundă** (`policy_frequency = 1`),
  deci un episod are **cel mult ~11 pași**. Episoadele fiind scurte, antrenarea e rapidă.
- Episodul se termină imediat la **coliziune** (`terminated`) sau la expirarea timpului (`truncated`).

### 2.2 `roundabout-v0` vs `roundabout-v1`
`roundabout-v1` = `roundabout-v0` + `neighbour_vehicles_connected_lanes = True`: vecinii sunt
detectați corect și pe benzile conectate (introdus în highway-env 1.12). Drumul, vehiculele și
recompensa sunt identice cu `v0`. Folosim **highway-env ≥ 1.12** (ultima versiune: 1.12.2).

În `roundabout-v1` sunt **4 alte vehicule**, așezate fix în cod: unul care intră din vest, două în sens și unul care intră din est.
Pentru **trafic aglomerat** folosim **`roundabout-generic-v1`**, care permite configurarea razei (`roundabout_radius`),
a numărului de benzi (`roundabout_lanes`) și a numărului de vehicule (`vehicles_count`, implicit 5).
Atenție: în varianta generic durata implicită e `duration = 17` s, nu 11.

### 2.3 Observația (starea)
Implicit `Kinematics`: o matrice **5 × 5**:

| | presence | x | y | vx | vy |
|---|---|---|---|---|---|
| ego | 1 | … | … | … | … |
| vecin 1 | 1 | … | … | … | … |
| … | | | | | |
| vecin 4 | 0/1 | … | … | … | … |

- Rândul 0 este mașina noastră; rândurile 1–4 sunt cele mai apropiate vehicule.
- Coordonatele sunt **absolute** și **normalizate** în [-1, 1] (x, y ∈ [-100, 100] m; vx, vy ∈ [-15, 15] m/s).
- `presence = 0` înseamnă „nu există vehicul pe acest rând”.

### 2.4 Acțiunile
`DiscreteMetaAction`, 5 acțiuni discrete:

| Index | Acțiune | Efect |
|---|---|---|
| 0 | `LANE_LEFT` | schimbă pe banda din stânga |
| 1 | `IDLE` | păstrează banda și viteza |
| 2 | `LANE_RIGHT` | schimbă pe banda din dreapta |
| 3 | `FASTER` | trece la viteza țintă următoare |
| 4 | `SLOWER` | trece la viteza țintă anterioară |

Vitezele țintă sunt `[0, 8, 16]` m/s.

### 2.5 Recompensa originală

$$r = \text{lmap}\big(-1\cdot\text{crashed} + 0.2\cdot\frac{\text{speed\_index}}{2} - 0.05\cdot\text{lane\_change},\ [-1, 0.2] \to [0, 1]\big)\cdot \text{on\_road}$$

| Componentă | Coeficient |
|---|---|
| `collision_reward` | -1 |
| `high_speed_reward` | +0.2 (proporțional cu indicele vitezei: 0, 0.5, 1) |
| `lane_change_reward` | -0.05 (la acțiunile 0 și 2) |
| `normalize_reward` | True, adică recompensa e scalată în [0, 1] |

**Observație importantă:** recompensa nu are un bonus explicit pentru ieșirea din sens. Accidentul este penalizat
mai ales indirect, pentru că **termină episodul** și agentul pierde recompensele pașilor rămași.
De aici apare riscul de *reward hacking*: agentul poate învăța să meargă foarte încet ca să fie în siguranță.
Calculat exact, cu normalizarea $r = (r_{brut} + 1) / 1.2$:

| Situație (un pas) | Recompensă |
|---|---|
| 16 m/s, fără accident | 1.000 |
| 8 m/s | 0.917 |
| **stă pe loc** | **0.833** |
| accident | ~0–0.17, apoi episodul se termină |

Dacă stă pe loc tot episodul, agentul pierde doar ~17% față de condusul perfect. De aceea măsurăm separat
rata de succes și viteza medie și testăm o recompensă modificată (secțiunea 4).

---

## 3. Agenții

| Agent | Familie | Curs | Implementare | Rol în proiect |
|---|---|---|---|---|
| `RandomAgent` | – | – | proprie | limita de jos |
| `RuleBasedAgent` | euristică | – | proprie | referință „bun-simț” (frânează dacă e cineva aproape) |
| **Q-Learning tabular** (+ SARSA, opțional) | value-based, tabular | #3, #4 | **proprie** | arată limitele tabelelor pe stări continue |
| **DQN**, Double DQN, Dueling DQN | value-based, deep | #5, #6 | **proprie (PyTorch)** | algoritmul principal |
| **PPO** (sau A2C) | policy-based / actor-critic | #7, #8 | Stable-Baselines3 | comparație policy-based vs value-based |

### 3.1 Q-Learning tabular: discretizarea stării
Observația e continuă, așa că pentru tabel o reducem la câteva variabile discrete, de exemplu:
- indicele vitezei proprii: {0, 1, 2};
- banda curentă: {interioară, exterioară};
- faza traseului: {apropiere, în sens, ieșire} (din poziția x, y);
- distanța până la cel mai apropiat vehicul relevant: {aproape, mediu, departe};
- (opțional) vehiculul apropiat se apropie sau se îndepărtează?

Rezultă un spațiu de ordinul sutelor de stări × 5 acțiuni, deci un tabel mic și ușor de învățat.

### 3.2 DQN
- Intrarea: observația 5×5 aplatizată (25 de valori).
- Rețea MLP: 25 → 256 → 256 → 5 (câte o valoare Q pentru fiecare acțiune).
- Replay buffer, target network, ε-greedy cu decay.
- Variante: **Double DQN** (corectează supraestimarea) și **Dueling DQN** (separă V(s) și A(s, a)).

### 3.3 PPO
- `stable_baselines3.PPO("MlpPolicy", env, ...)`.
- Hiperparametrii de bază: `learning_rate`, `n_steps`, `batch_size`, `gamma`, `clip_range`, `ent_coef`.

---

## 4. Modificări aduse mediului

1. **Densitatea traficului:** `roundabout-generic-v1` cu `vehicles_count` ∈ {5, 10, 15}.
2. **Reward shaping:**
   - penalizare mai mare pentru coliziune;
   - bonus la terminarea traseului (ego-vehicle a ajuns pe ieșirea de nord);
   - penalizare pentru viteză 0 (contra strategiei „stau pe loc, deci nu mă lovesc”).
3. (Opțional) **Observație alternativă:** `OccupancyGrid` în loc de `Kinematics`.
4. (Opțional) **Curriculum:** antrenare întâi cu trafic rar, apoi cu trafic dens.

Fiecare modificare se compară cu versiunea originală (ablație).

---

## 5. Metrici și protocol de evaluare

| Metrică | Definiție |
|---|---|
| Recompensa medie / episod | suma recompenselor, mediată pe episoadele de evaluare |
| **Rata de accidente** | % episoade terminate prin coliziune |
| **Rata de succes** | % episoade în care ego-vehicle a ieșit pe ieșirea de nord fără coliziune |
| Viteza medie | m/s, ca să depistăm agenții „prea prudenți” |
| Lungimea episodului | pași până la final |

Protocol:
- fiecare configurație se antrenează pe **≥ 3 seed-uri**;
- evaluarea se face pe **100 de episoade**, cu politică **greedy** (fără explorare) și seed-uri de test separate de cele de antrenare;
- curbele de învățare se raportează ca **medie ± deviație standard** pe seed-uri;
- toți agenții folosesc **același** script de evaluare (`evaluate.py`).

---

## 6. Structura repository-ului (propusă)

```
proiect/
├── README.md
├── TASKS.md
├── requirements.txt
├── env_config.py          # configurația mediului + wrapper pentru recompensa modificată
├── agents/
│   ├── baselines.py       # RandomAgent, RuleBasedAgent
│   ├── qlearning.py       # Q-Learning / SARSA tabular + discretizare
│   ├── dqn.py             # DQN, Double DQN, Dueling DQN (PyTorch)
│   └── ppo_sb3.py         # PPO cu Stable-Baselines3
├── train.py               # python train.py --agent dqn --seed 0 --config configs/dqn.yaml
├── evaluate.py            # evaluare comună pentru toți agenții
├── configs/               # hiperparametri (yaml/json)
├── notebooks/
│   ├── 01_explorare_mediu.ipynb
│   └── 02_grafice.ipynb
├── results/               # loguri csv, modele salvate
└── videos/                # GIF-uri / mp4 cu agenții
```

---

## 7. Instalare

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "highway-env>=1.12" gymnasium torch stable-baselines3 numpy pandas matplotlib tqdm moviepy
```

Test rapid:

```python
import gymnasium as gym
import highway_env  # noqa: F401  (înregistrează mediile)

env = gym.make("roundabout-v1", render_mode="human")
obs, info = env.reset(seed=0)
done = truncated = False
while not (done or truncated):
    obs, reward, done, truncated, info = env.step(env.action_space.sample())
env.close()
```

---

## 8. Rulare (după implementare)

```bash
python train.py --agent qlearning --seed 0
python train.py --agent dqn --variant double --seed 0
python train.py --agent ppo --seed 0
python evaluate.py --agent dqn --checkpoint results/dqn_seed0.pt --episodes 100
```

---

## 9. Rezultate

*(se completează la final)*

| Agent | Recompensă medie | Rata de accidente | Rata de succes | Viteză medie |
|---|---|---|---|---|
| Random | | | | |
| Rule-based | | | | |
| Q-Learning | | | | |
| DQN | | | | |
| Double/Dueling DQN | | | | |
| PPO | | | | |

---

## 10. Echipa

| Membru | Responsabilitate principală |
|---|---|
| | Mediu + evaluare + baseline-uri |
| | Q-Learning tabular |
| | DQN + variante |
| | PPO + experimente |
| | Grafice, video, prezentare |

---

## 11. Bibliografie

- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, ed. 2.
- E. Leurent, *An Environment for Autonomous Driving Decision-Making* (Highway-Env), https://github.com/Farama-Foundation/HighwayEnv
- V. Mnih et al., *Human-level control through deep reinforcement learning* (DQN), Nature 2015.
- H. van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*, 2016.
- Z. Wang et al., *Dueling Network Architectures for Deep RL*, 2016.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Stable-Baselines3: https://stable-baselines3.readthedocs.io
