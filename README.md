# DJ-25m: an AI F-16 pilot trained on one laptop GPU

![DJ-25m in pursuit in a real finals game: its gun bursts around the opponent ahead](docs/figures/cover.jpg)

**DJ-25m** is a reinforcement-learning fighter pilot for 1v1 F-16 air combat in the JSBSim flight simulator.
It was trained on **one RTX 4060 laptop GPU**, then flown in a national AI pilot tournament against 44 teams.
On day one it won all **4 of 4 games**, 3 of them by shooting the opponent down, and advanced to the **Top 16**.
It ran the whole event with **zero program errors**.

![Training pipeline and match data flow](docs/figures/fig1_pipeline.png)

## Highlights

| | |
|---|---|
| **65,536 F-16s at once** | A GPU re-implementation of the official JSBSim F-16 runs 32,768 duels in parallel on a laptop. Median attitude error against JSBSim is **0.058 deg**. |
| **48.5 billion decisions** | About 150 years of simulated flying, done in 24 days of training. |
| **1,229 wins of 1,230** | Score of DJ-25m against 41 unseen external opponents under the official scoring rules. |
| **Sealed exam: 4 -> 29 wins of 60** | Wins against an exploiter that was never trained on: the previous champion got 4, DJ-25m got 29. |
| **4-0 at the national finals** | 2026 Aegis Cup AI Pilot Challenge (Taiwan, 44 teams): 4 wins on day one, Top 16. |
| **3.2 MB, numpy only** | The tournament model is a 105 -> 768 -> 768 -> 84 network. It needs no torch and no GPU at match time. |

Also awarded **Honorable Mention** in the AI Implementation track of ICQI 2026 (47 teams).

## What it does

Each player in the tournament flies one F-16 against one opponent. The organizer's host computer runs the simulation:

- Both aircraft fly in JSBSim's 6-DOF F-16 at 60 Hz.
- Every frame, each player receives 26 numbers over UDP and answers with stick, rudder and throttle.
- The official scoring rewards nose-on, in-range position (S_adv, scored every frame).
- Holding the enemy inside a 2-degree gun cone for 3 cumulative seconds is a kill and wins the round.
- Crashing below 50 m loses outright.
- A round lasts 5 minutes, and a match is best of three.

DJ-25m reads only what the host sends: its own state, plus the opponent's position and velocity.
From that it builds a 105-number observation and decides every 6 frames (10 Hz).
Everything it does is learned: no rules, scripts or override logic sit on top of the network.

## Methodology

![Method: PPO actor-critic with a privileged critic](docs/figures/fig5_method.png)

DJ-25m is a deep reinforcement-learning policy. It was trained with PPO by self-play inside an iterated league.

| Component | Design |
|---|---|
| **Problem** | A two-player, zero-sum, partially observed Markov game. Each side sees only the packet the host sends. |
| **Policy (actor)** | MLP 105 -> 768 -> 768 -> 84, tanh, orthogonal init. A factorised categorical action over 4 control channels (aileron, elevator, rudder, throttle) x 21 discrete levels. It decides every 6 frames (10 Hz), and the match flies its argmax. |
| **Observation (105)** | Own state, relative geometry (range, closure rate, aspect and antenna-train angles), an opponent-state estimator from position and velocity, a ground-recovery margin, and the last 5 commands. Running normalisation is frozen after 1e9 decisions. |
| **Value function (critic)** | An asymmetric actor-critic. The critic also sees 38 privileged features: the opponent's true attitude, rates and last commands, both scores and the time left. It also gets an opponent-identity one-hot. MLP 768 -> 768 -> 1, used in training only. |
| **Optimiser** | PPO with clip 0.2, GAE lambda 0.95, 4 epochs, minibatch 32,768 and approximate-KL early stop 0.03. Gradient clip 0.5, return normalisation and decaying learning-rate and entropy schedules. Truncated episodes bootstrap from the critic. |
| **Reward** | Per decision, the change in the official advantage-score difference, S_adv(me) - S_adv(opponent). Plus the official kill score and +-10 for a win or loss under the official rules. A crash is charged exactly like being shot down, so the ground is never an escape route. |
| **Reward shaping** | Zero-sum, potential-based aim shaping: F = gamma Psi(s') - Psi(s), with Psi = Phi(me) - Phi(opponent) and Phi = c max(0, 1 - TA/30 deg)^2 d(R). It leaves the optimal policy unchanged (Ng, Harada and Russell 1999). Because F(me) + F(opponent) = 0, attack is never bought with defence. |
| **Opponent sampling** | A mixture of self-play, past snapshots, scripted bots and a frozen pool of every earlier league member. Snapshots are gated at a 0.6 win rate. Pool opponents are drawn by prioritized fictitious self-play (PFSP), weight (1 - p_win)^2, times a prior that favours the newest exploiters. |
| **Robustness** | Physics domain randomisation, 0-2 frames of command latency, 3 % packet loss and staggered starts. Openings follow a curriculum: 70 % official, 10 % head-on, 20 % tail defence. |
| **Acceptance** | A new main agent is accepted only on CPU JSBSim, the tournament's own simulator, under the official rules. It must pass the sealed exam and beat the external opponent set. |

## How it was built

### 1. Flight dynamics on the GPU ([gpusim/fdm.py](gpusim/fdm.py))

An interpreter reads the official `f16.xml` and evaluates it as torch tensors over a batch of aircraft:

- the aerodynamic functions and tables
- the fly-by-wire flight-control system, component by component
- the F100 turbine engine

So the flaperon behaviour, alpha limiter and FBW quirks of the tournament aircraft come out exactly as in JSBSim.
It also matches JSBSim's model execution order, integrators, standard atmosphere and gravity.
On random stick inputs the median attitude error against JSBSim is 0.058 deg.
This is what makes billions of training decisions affordable on a laptop.

### 2. A training world that matches the tournament ([gpusim/env.py](gpusim/env.py))

- **Scoring:** the official rules, applied frame by frame and in the official order of tie-breaks.
- **Observation:** built exactly like the match-time observation. The CPU and GPU versions agree within 1e-3 per feature.
- **Openings:** a curriculum of official, head-on and tail-chase starts.
- **Robustness:** narrow physics randomisation, 0-2 frames of command latency and 3 % packet loss.
- **Reward shaping:** zero-sum and potential-based (Ng et al. 1999), so the optimal policy is unchanged. It guides aiming without trading defence for attack.

### 3. Iterated league with dedicated exploiters and sealed exams

![Iterated league](docs/figures/fig2_league.png)

Self-play alone tends to go in circles, so the pilot was trained as a league, in the style of AlphaStar:

- **Main agents** train with PPO against a mix of self-play, their own snapshots, scripted bots and a frozen pool of every earlier agent.
- **Exploiters** train against one frozen main agent only. Each has a different brief: whole-round score, double kill score, long-range points, ground lures, short horizon, or training from scratch. Their job is to find that champion's weaknesses.
- **The next main agent** starts from the champion and patch-trains on a pool weighted toward those exploiters.
- **Sealed exam:** one exploiter per generation never enters any training pool. It is used only to test the next main agent, which has to beat its predecessor there before it is accepted.

DJ-25m is the 10th main generation.

![Generation by generation](docs/figures/fig3_generations.png)

### 4. A match client that cannot crash ([dogfight/player.py](dogfight/player.py), [pilot/match_pilot.py](pilot/match_pilot.py))

Nobody may touch the machine once a match starts, so the client is built to recover by itself:

- **Fully local at match time:** the policy runs in numpy, and every 60 Hz packet is answered within the frame.
- **Self-healing UDP link:** it survives send and receive errors, re-binds after a pulled cable and retries until the network card is up.
- **Checkpoints:** round memory is saved every second, so a restarted process resumes the round in progress.
- **Exception fallback:** any error in a single frame falls back to a safe command and is logged.

It was tested on the real host over a real LAN, including a mid-round process kill and a cable pull.

![National finals, day one](docs/figures/fig4_finals.png)

## Quick start

You need Python 3.11.

```bash
pip install -r requirements.txt          # numpy, jsbsim, pytest (+ torch with CUDA for the GPU F-16)
```

### Watch DJ-25m fly

The demo video shows DJ-25m in real finals games: [youtu.be/y413siThA1A](https://www.youtube.com/watch?v=y413siThA1A).
This repository holds the GPU F-16, the official scorer, the match client and the policy format DJ-25m flies in.
The league trainer and the tournament weights are not distributed.

### Run the tests

```bash
python -m pytest
```

### Run a local match

CPU JSBSim with official scoring. Each side is a scripted bot or a trained policy (`.npz` in the `rl.model.export` format):

```bash
python tools/run_match.py pursuit hostp2 --rounds 5 --seed 1 --acmi        # writes runs/*.acmi
python tools/run_match.py path/to/policy.npz hostp2 --rounds 10 --seed 1
```

The `.acmi` files open in [Tacview](https://www.tacview.net/) for a 3D replay.

### Fly it in a tournament

This uses the same UDP protocol as the official host:

```bash
DOGFIGHT_POLICY=path/to/policy.npz python -m dogfight.player --listen-ip 192.168.1.3 --host-ip 192.168.1.1 --log runs/match/r1.csv
```

## Repository layout

| Path | Contents |
|---|---|
| `gpusim/fdm.py` | Batched JSBSim-equivalent F-16 on the GPU (aero, FCS, engine, atmosphere) |
| `gpusim/env.py` | Batched duels with official scoring and the exact match-time observation |
| `gpusim/bots_gpu.py` | Scripted opponents on the GPU |
| `rl/` | Observation builder, policy network, CPU reference environment |
| `pilot/match_pilot.py` | numpy-only tournament pilot |
| `dogfight/player.py` | Tournament UDP client |
| `dogfight/score/rules.py` | Official scoring and round arbitration |
| `dogfight/sim/` | CPU JSBSim 1v1 match runner, scripted bots, ACMI export |
| `dogfight/supervisor/`, `dogfight/tactics/` | Ground-recovery model and opponent estimator used by the observation |
| `tools/` | `run_match.py` (local matches), `fdm_compare.py` (GPU vs JSBSim trace) |

## What's next

- **Multi-aircraft engagements:** 2v2 and beyond, on the same GPU world.
- **Human-in-the-loop training:** pilots fly against the league in real time.
- **More hardware:** the same pipeline scaled to more than one GPU.

## License

- **Code:** MIT. See [LICENSE](LICENSE).
- **DJ-25m weights:** not distributed; all rights reserved.
- **JSBSim and its F-16 model** are distributed with the `jsbsim` Python package under their own license.
