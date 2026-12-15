# Checkers Reinforcement Learning

A self-play experiment comparing tabular Q-learning and a convolutional Double DQN agent in checkers. It includes Python training scripts, a Pygame match viewer, saved checkpoints and CSV/JSON match records.

## Recorded results

| 50-game series | Q-learning wins | Double DQN wins | Draws |
| --- | ---: | ---: | ---: |
| [Series 1](Damas_CNN/match_results_20260327_113329.json) | 15 | 35 | 0 |
| [Series 2](Damas_CNN/match_results_20260327_155758.json) | 17 | 33 | 0 |

The report discusses Series 1. Both saved series identify the same checkpoint filenames and alternate which agent plays first. The results describe these head-to-head runs. Evaluation across independent training seeds and external opponents remains open.

[Read the technical report (.docx)](docs/Checkers_Reinforcement_Learning_Report.docx)

## Run locally

From the repository root, create a Python environment and install the dependencies. Python 3.12 is the reference version suggested by the supplied archive.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd Damas_CNN
..\.venv\Scripts\python.exe match_v1.py --games 2 --device cpu
```

The match viewer opens a Pygame window and writes a timestamped CSV and JSON. Use checkpoints from a trusted source, since the loaders deserialize Python and PyTorch objects.

## Train and inspect

Run these commands from `Damas_CNN` using the same environment. The example training commands use separate output names to preserve the supplied checkpoints.

```powershell
..\.venv\Scripts\python.exe checkers_selfplay_visual_rl_rebuilt.py --episodes 4000 --no-gui --skip-final-demo --save-model local-q.pkl --save-metrics local-q.json
..\.venv\Scripts\python.exe checkers_dqn_match_ready_fixed.py train --episodes 8000 --device cpu --model-path local-dqn.pt --metrics-path local-dqn.json
..\.venv\Scripts\python.exe plot_match_results.py --input match_results_20260327_113329.json --save local-results.png --no-show
```

| File | Role |
| --- | --- |
| [checkers_selfplay_visual_rl_rebuilt.py](Damas_CNN/checkers_selfplay_visual_rl_rebuilt.py) | Tabular Q-learning trainer and checkpoint loader |
| [checkers_dqn_match_ready_fixed.py](Damas_CNN/checkers_dqn_match_ready_fixed.py) | Double DQN training, evaluation and plotting |
| [match_v1.py](Damas_CNN/match_v1.py) | Visual head-to-head evaluation and results export |
| [plot_match_results.py](Damas_CNN/plot_match_results.py) | Charts from saved match records |
