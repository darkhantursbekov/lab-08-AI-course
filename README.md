# ShopLearn — Lab 08

A command-line Q-learning agent for an inventory shop. It can stop and continue learning without replaying previous experience. The supplied `lab08_core.py` defines the environment and scoring and is left unchanged.

## Setup (Python 3.12)

```sh
 git clone https://github.com/darkhantursbekov/lab-08-AI-course.git
 cd lab-08-AI-course
 python3.12 -m venv .venv
 source .venv/bin/activate
 python -m pip install -r requirements.txt
 python -m pytest -q
```

## Run

```sh
python -m shoplearn train --fee 200 --days 99 --seed 7 --out checkpoints/agent.npz
python -m shoplearn train --fee 200 --days 201 --seed 7 --resume checkpoints/agent.npz --out checkpoints/agent.npz
python -m shoplearn evaluate checkpoints/agent.npz
python -m shoplearn train --fee 200 --days 300 --seed 7 --out checkpoints/full.npz
python -m shoplearn evaluate checkpoints/full.npz
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

The evaluation JSON for the two 300-day runs should match, including the Q-table SHA-256. `train` takes the number of additional days, not a target total. The two seed streams and the visit counts are restored from the checkpoint.

Optional training arguments: `--alpha` in (0, 1] (default 0.5), `--half-life` greater than zero (default 50; `inf` is supported), `--epsilon` in [0, 1] (default 0.2). Omitted options inherit saved values on resume. The fee and seed must match the saved values. Evaluation reports the greedy policy, its exact expected discounted score, the value-iteration optimum and regret. Compare uses the three supplied strategy drivers and reports statistics without wall-clock times. Invalid inputs produce a nonzero exit code and an error on stderr.

## Layout

`learners.py` implements the three RL functions. `session.py` owns live training state; `checkpoint.py` reads and writes versioned NPZ files. `__main__.py` exposes the CLI. The tests include the instructor's checks, reference-loop equivalence and resume across episode boundaries. GitHub Actions runs pytest on every push.
