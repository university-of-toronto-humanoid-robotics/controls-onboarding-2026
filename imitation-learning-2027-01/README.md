# behaviour-cloning-2027-01

UTHR controls onboarding: learning a manipulation policy from demonstrations with **Behaviour Cloning (BC)**, **DAgger** and **RLPD**.

A robot arm must push the cube of a commanded colour onto a goal pad. An MPC expert gives demonstrations, but they are *noisy*: the demonstrator jitters, sometimes stalls, and sometimes heads to the wrong spot. You implement three algorithms that learn from these demos and compare them:

| Algorithm | Learns from | Needs |
|---|---|---|
| BC | the demos only | nothing else |
| DAgger | the demos + expert labels on the states *your policy* visits | an expert you can query at any state |
| RLPD | the demos + its own experience + the reward | a reward function and lots of env steps |

You only write the core of each algorithm. Everything else (environment, expert, networks, replay buffer, evaluation, viewer) is provided.

---

## 1. Setup

Python 3.10 or newer.

```bash
cd behaviour-cloning-2027-01
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Check that it runs:

```bash
python watch.py --expert          # a window opens and the MPC expert pushes cubes
```

> On **macOS** use plain `python`, not `mjpython`.

Then generate the demonstrations (takes about 6 minutes):

```bash
python collect_demos.py           # 150 noisy demos -> data/demos.npz
python watch.py --noisy-expert    # this is what your demos look like
```

---

## 2. What's in the folder

| File | Edit it? | Purpose |
|---|---|---|
| `bc.py` | **YES (Task 1)** | Behaviour cloning |
| `dagger.py` | **YES (Task 2)** | DAgger |
| `rlpd.py` | **YES (Task 3)** | RLPD |
| `train.py` | No | `python train.py {bc,dagger,rlpd}`: trains, saves `runs/<algo>.pt`, evaluates |
| `watch.py` | No | Watch the expert or a trained policy |
| `collect_demos.py` | No | Runs the noisy expert and saves `data/demos.npz` |
| `expert.py` | No (but read it) | MPPI expert with a trajectory diversity reward, and the noise wrapper |
| `common.py` | No (but read it) | Networks, replay buffer, evaluation |
| `env.py`, `scene.xml` | No | The MuJoCo environment |

Hyperparameters are in the `CONFIG` dict at the top of each algorithm file. Change them by editing the file.

### The environment

```
   top view            +y
                        ↑
   arm base ▮── tip ●   ·    ■ ■ ■ cubes (random)    ◯ goal pad      → +x
                                                       (purple, fixed)

   ■ red    small  (2 cm), 50 g
   ■ green  medium (3 cm), 150 g
   ■ blue   large  (4 cm), 400 g
```

- **Robot:** a 3-joint arm with a round pusher tip. Cartesian servos hold the tip at a fixed height, so you only command where it moves in x and y.
- **Episode:** the cubes start at random positions, and one colour is chosen as the target. An episode is at most 60 steps at 10 Hz.
- **Action** (2 numbers in [-1, 1]): which way, and how far, the tip moves this step.
- **Observation** (15 numbers): the tip position, the target cube relative to the tip, the goal relative to the target cube, every cube relative to the tip, and a one-hot code for the target colour. See the top of `env.py`.
- **Reward:** dense. It is higher when the tip is near the target cube and the cube is near the goal, with a bonus for success.
- **Success:** the target cube's centre is within 5 cm of the goal centre. This ends the episode.

### The expert and the demos

`expert.py` contains an **MPPI** controller: a sampling-based model predictive controller. At every step it copies the simulator state and imagines 32 short futures in its own copy of the simulator. Each future follows a simple hand-written push controller (get behind the cube, then push) with random perturbations added. The expert scores the futures with a cost and executes the cost-weighted average. It succeeds almost every time, but it is slow (about 0.1 s per action) and it needs the true simulator state. Neither is available on a real robot.

While collecting demos, the expert also gets a **trajectory diversity reward**. It earns a small bonus for paths that differ from the demos it already made. Without it, every demo approaches the cube in the same way, and the dataset only covers a thin tube of states.

`NoisyExpert` then corrupts the demos the way a tired human teleoperator would. It adds jitter to every action, it **stalls** (does nothing for a few steps), and it goes to the **wrong spot** (often a distractor cube) before recovering. About 80% of the demos still succeed. The demos store the actions that were *actually executed*, noise included.

---

## 3. Task 1: Behaviour cloning

**Where:** `bc.py`: `bc_loss()` (1a) and the training step inside `train_bc()` (1b).

BC is supervised learning. The policy sees an observation from the demos and must predict the demonstrator's action.

```bash
python train.py bc
python watch.py --policy runs/bc.pt
```

**Done when:** the loss goes down and the evaluation success rate is clearly above 0. Expect roughly 25–35%, far below the demos themselves (~85%). That gap is the point.

**Think about:**
- Watch the BC policy. Where does it go wrong? Does it fail at the start of an episode or later? Why do small mistakes snowball?
- The demos contain stalls and wrong-spot excursions. What does a regression loss do with a state where the demonstrator sometimes went left and sometimes went right?
- Set `only_successful=True` in `CONFIG`. Does dropping the failed demos help? Why or why not?
- Run `python collect_demos.py --clean --out data/clean.npz`, then `python train.py bc --demos data/clean.npz`. How much of BC's gap is due to the noise, and how much remains even with perfect demos?

## 4. Task 2: DAgger

**Where:** `dagger.py`: `rollout_and_label()` (2a) and the DAgger loop in `train()` (2b). It reuses your `train_bc()`.

Reading: [Imitation learning: BC and DAgger (MLQ Academy)](https://mlq.ai/academy/how-robots-work/imitation-learning/). Original paper: [Ross, Gordon, Bagnell, 2011](https://arxiv.org/abs/1011.0686).

BC only learns about states the demonstrator visited. DAgger runs **your** policy, asks the expert *"what would you have done here?"* at every state it reaches, adds those labelled states to the dataset, and retrains. Early iterations let the expert drive part of the time, so that episodes don't fall apart immediately. Later iterations hand control to the learner.

```bash
python train.py dagger            # ~10 min: every expert query runs MPC
python watch.py --policy runs/dagger.pt
```

**Done when:** the success rate goes up over the iterations and ends clearly above your BC result (expect roughly 45–60%; the per-iteration numbers are noisy because they use only 20 episodes).

**Think about:**
- The DAgger labels come from the *clean* expert, but the demos are noisy. Try `keep_demos=False`. What changes?
- Why do states the learner visits matter more than more demos of the expert?
- What does DAgger cost that BC does not? Could you run DAgger with a human expert? With this MPC expert on a real robot?

## 5. Task 3: RLPD

**Where:** `rlpd.py`, methods 3a–3f of the `RLPD` class. The interaction loop in `train()` is provided.

Reading: [RLPD algorithm reference (RLinf docs)](https://rlinf.readthedocs.io/en/latest/rst_source/reference/algorithms/rlpd.html). Original paper: [Ball, Smith, Kostrikov, Levine, 2023](https://arxiv.org/abs/2302.02948).

RLPD is Soft Actor-Critic plus a few changes that let it use the demos well:
- **Symmetric sampling:** each batch is half demo data, half online data.
- **LayerNorm in the critic:** provided in `common.EnsembleCritic`.
- **A critic ensemble with a random-subset min in the target.**
- **Several critic updates per environment step (the UTD ratio).**

It does not imitate the demos. It uses them as extra experience, and it learns from the **reward**, so it can do better than a noisy teacher.

Implement the methods in this order: 3a sample_batch, 3e soft_update, 3b critic_loss, 3c actor_loss, 3d temperature_loss, 3f update. The SAC paper ([Haarnoja et al., 2018](https://arxiv.org/abs/1812.05905)) is the reference for 3b–3d.

```bash
python train.py rlpd              # ~10–15 min on a laptop CPU
python watch.py --policy runs/rlpd.pt
```

The log prints the evaluation success rate every 5000 steps.

**Done when:** the evaluation success rate rises steadily and ends well above BC, and usually above DAgger (expect 80%+ by 10k steps).

**Think about:**
- Replace the symmetric sampling with uniform sampling from one buffer that holds demos and online data together. What happens early in training?
- Set `utd_ratio` to 1, and then to 8. Which runs learn faster per environment step, and which per minute of wall-clock time?
- The demos contain failures, stalls and wrong turns. Why does that hurt BC so much more than RLPD?
- RLPD needs no expert queries, but it needs a reward and many environment steps. When would you prefer it over DAgger?

## 6. Compare

Fill in this table and bring it to the review meeting:

| | success rate | train time | expert queries | env steps |
|---|---|---|---|---|
| Noisy demos (the teacher) | | | | |
| BC | | | | |
| DAgger | | | | |
| RLPD | | | | |

All three use the same 50 evaluation episodes (`common.evaluate`), so the numbers can be compared directly.

---

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `Not implemented yet -> Task ...` | That TODO is still empty. The message tells you which one. |
| `No demos at data/demos.npz` | Run `python collect_demos.py` first. |
| BC loss doesn't go down | Gradients not cleared each step, or the loss compares the wrong tensors (check shapes). |
| RLPD critic loss grows without bound | A gradient leaks into the target, or terminal transitions still bootstrap. |
| RLPD alpha goes to 0 or explodes | Sign error in the temperature loss, or gradients flowing into the actor through it. |
| Window doesn't open on Linux | `sudo apt install libglfw3 libgl1` |
