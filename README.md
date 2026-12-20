# Adaptive Poker Engine: GTO Equilibrium Solver & Bayesian Opponent Exploiter

An algorithmic game-theoretic engine and multi-agent simulation arena for imperfect-information games (Kuhn Poker, Leduc Hold'em, and Texas Hold'em hand representations). 

The engine unifies **Game-Theoretic Optimal (GTO)** equilibrium computation via **CFR+** with **safe Bayesian opponent exploitation** via **Dirichlet-multinomial belief updates and shrinkage estimators**, mirroring the duality between theoretical no-arbitrage pricing and risk-adjusted alpha extraction in quantitative finance.

---

## 1. System Architecture

```
                                  [Extensive-Form Game Tree]
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
         ┌─────────────────────────┐                     ┌─────────────────────────┐
         │   MODULE 1: CFR+ SOLVER │                     │  MODULE 2: BAYESIAN     │
         │   (Nash Equilibrium)    │                     │  OPPONENT TRACKER       │
         ├─────────────────────────┤                     ├─────────────────────────┤
         │ • Regret Matching+      │                     │ • Dirichlet Conjugate   │
         │ • Regret Clipping at 0  │                     │   Priors                │
         │ • Linear Weighting      │                     │ • KL Divergence Metric  │
         │ • Best-Response Engine  │                     │ • Behavioral Classifier │
         └────────────┬────────────┘                     └────────────┬────────────┘
                      │                                               │
                      │           ┌───────────────────────┐           │
                      └──────────►│  MODULE 3: ADAPTIVE   │◄──────────┘
                                  │  SHRINKAGE EXPLOITER  │
                                  ├───────────────────────┤
                                  │ • Safe Shrinkage: λ   │
                                  │ • Dynamic Best-Resp.  │
                                  │ • Bounded Risk        │
                                  └───────────┬───────────┘
                                              │
                                              ▼
                                 ┌─────────────────────────┐
                                 │    MODULE 4: ARENA      │
                                 ├─────────────────────────┤
                                 │ • Position Alternation  │
                                 │ • Winrate (BB/100)      │
                                 │ • Sharpe & Trajectories │
                                 └─────────────────────────┘
```

---

## 2. Core Mathematical Formulations

### A. Counterfactual Regret Minimization (CFR+)
For an extensive-form game with imperfect information, the counterfactual regret of action $a$ at information set $I$ on iteration $t$ is:

$$r^t(I, a) = v^{\sigma^t}(I \cdot a) - v^{\sigma^t}(I)$$

In **CFR+**, negative cumulative regrets are floored at zero:

$$R^{t+1}(I, a) = \max\left(0, R^t(I, a) + \pi_{-i}^{\sigma^t}(I) \cdot r^t(I, a)\right)$$

Action probabilities are selected via **Regret Matching**:

$$\sigma^{t+1}(I, a) = \frac{R^{t+1}(I, a)}{\sum_{a'} R^{t+1}(I, a')}$$

The average strategy is linearly weighted by iteration $t$:

$$\bar{\sigma}^T(I, a) = \frac{\sum_{t=1}^T t \cdot \pi_i^{\sigma^t}(I) \cdot \sigma^t(I, a)}{\sum_{t=1}^T t \cdot \pi_i^{\sigma^t}(I)}$$

This yields provable empirical convergence of $O(1/T)$, significantly outperforming vanilla CFR's $O(1/\sqrt{T})$.

### B. Bayesian Opponent Modeling
At each information set $I$, the opponent's action probability vector $\boldsymbol{\theta}_I$ is modeled via a **Dirichlet-Multinomial** conjugate prior:

$$\boldsymbol{\theta}_I \sim \text{Dirichlet}(\boldsymbol{\alpha}_I), \quad \boldsymbol{\alpha}_I = \kappa \cdot \boldsymbol{\sigma}_{\text{GTO}}(I)$$

Upon observing opponent action $a_k$, conjugate posterior updating yields:

$$\boldsymbol{\alpha}_I \leftarrow \boldsymbol{\alpha}_I + \mathbf{e}_k$$

The posterior mean and variance are:

$$\hat{\theta}_I(k) = \frac{\alpha_I(k)}{\sum_j \alpha_I(j)}, \quad \text{Var}(\theta_I(k)) = \frac{\hat{\theta}_I(k)(1 - \hat{\theta}_I(k))}{\sum_j \alpha_I(j) + 1}$$

### C. Deviation Significance via Kullback-Leibler (KL) Divergence
To distinguish genuine behavioral bias from sample noise:

$$D_{\text{KL}}(\hat{\boldsymbol{\theta}}_I \parallel \boldsymbol{\sigma}_{\text{GTO}}(I)) = \sum_{k=1}^K \hat{\theta}_I(k) \ln\left(\frac{\hat{\theta}_I(k)}{\sigma_{\text{GTO}}(I, k) + \epsilon}\right)$$

### D. Safe Adaptive Exploitation (Bayesian Shrinkage)
Rather than abruptly jumping to full exploitation (which leaves the agent vulnerable to counter-exploitation), the strategy blends equilibrium defense with the empirical best-response:

$$\boldsymbol{\sigma}^*(I) = (1 - \lambda_I) \boldsymbol{\sigma}_{\text{GTO}}(I) + \lambda_I \boldsymbol{\sigma}_{\text{Exploit}}(I)$$

where the shrinkage parameter $\lambda_I \in [0, \lambda_{\max}]$ is a function of sample count $N_I$ and KL divergence:

$$\lambda_I = \lambda_{\max} \cdot \left(1 - \exp\left(-\frac{N_I}{\tau}\right)\right) \cdot \min\left(1.0, \frac{D_{\text{KL}}}{\delta}\right)$$

With $\lambda_{\max} = 0.80$, the agent guarantees at least $20\%$ baseline GTO defense at all times.

---

## 3. Empirical Results & Benchmarks

### 1. Equilibrium Convergence (Kuhn Poker)

| Iterations | Vanilla CFR Exploitability | CFR+ Exploitability | Speedup Factor |
| :---: | :---: | :---: | :---: |
| 10 | 65.38 mbb/g | 57.34 mbb/g | 1.14x |
| 50 | 27.32 mbb/g | 21.36 mbb/g | 1.28x |
| 100 | 23.36 mbb/g | 14.79 mbb/g | 1.58x |
| 400 | 10.48 mbb/g | 7.64 mbb/g | 1.37x |
| 1,500 | 5.44 mbb/g | **3.92 mbb/g** | **1.39x** |

### 2. Multi-Agent Arena Performance (20,000 Hands Asymptotic Audit)

| Opponent Archetype | Strategy | Win Rate (BB/100) | Net Profit | $t$-Statistic ($p$-value) |
| :--- | :--- | :---: | :---: | :---: |
| **Calling Station** (Passive) | Pure GTO Baseline | +17.98 ± 1.03 | +3,597 BB | Baseline |
| | **Adaptive Hybrid** | **+27.12 ± 1.02** | **+5,425 BB (+51%)** | **$t = 6.30$ ($p < 10^{-9}$)** |
| **Maniac** (Hyper-Aggressive) | Pure GTO Baseline | +10.90 ± 1.13 | +2,181 BB | Baseline |
| | **Adaptive Hybrid** | **+20.73 ± 1.16** | **+4,147 BB (+90%)** | **$t = 6.07$ ($p < 10^{-8}$)** |
| **Random** (Uniform Noise) | Pure GTO Baseline | +16.81 ± 0.98 | +3,363 BB | Baseline |
| | **Adaptive Hybrid** | **+19.74 ± 1.02** | **+3,949 BB (+17%)** | **$t = 2.07$ ($p < 0.05$)** |

---

## 4. Interactive Arenas & Play Modes

### Setup
```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib pytest
.venv/bin/pytest -v
```

You can play live against the AI bots in a fair, unbiased setting with strict position alternation:

### A. Classic Heads-Up Texas Hold'em (52 Cards)
```bash
# Launch interactive 52-card Texas Hold'em (Preflop, Flop, Turn, River, Showdown):
.venv/bin/python play.py
```
- Full 52-card deck dealt randomly via unbiased shuffling.
- Real-time 5-of-7 hand ranking (e.g. Flush, Full House, Straight, Two Pair).
- The bot computes **sub-millisecond Monte Carlo equity** and **pot odds** on every street.
- Tracks your playstyle (VPIP, PFR, Aggression Factor) and adjusts in real time.

### B. Game-Theoretic Benchmark Games
```bash
# Play Kuhn Poker against the Adaptive CFR+ bot:
.venv/bin/python play.py --game kuhn

# Play Leduc Hold'em:
.venv/bin/python play.py --game leduc
```
