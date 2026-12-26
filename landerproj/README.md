# AI Lunar Lander — Reinforcement Learning

A small reinforcement-learning project that trains an agent to control a lunar lander
in the **Gymnasium `LunarLander-v3`** environment using **PPO (Proximal Policy Optimization)**
from Stable-Baselines3.

## Project goal

Explore how reward design affects an agent's learned behaviour by comparing three
reward configurations:

- **None (baseline):** uses the environment's original reward.
- **Broken:** adds a positive reward each frame while the lander is slow and upright.
- **Fixed:** rewards changes into the desired state and applies a small per-frame penalty.

The experiment illustrates that poorly designed reward shaping can encourage
undesirable behaviour and reduce task performance.

## Tools and technologies

- Python
- Gymnasium (`LunarLander-v3`)
- Stable-Baselines3
- PPO
- PyTorch
- Box2D

## Evaluation results

Each saved model was evaluated over 20 episodes.

| Reward configuration | Mean reward | Standard deviation |
|---|---:|---:|
| None (baseline) | 272.79 | 20.84 |
| Broken | -162.27 | 39.68 |
| Fixed | -47.63 | 29.20 |

**Interpretation:** The baseline achieved the highest mean reward. The fixed
shaping version performed better than the broken version, but did not outperform
the baseline in this run. Higher reward is better; reward values alone do not
prove that every episode landed safely, so the recorded videos should also be
reviewed.

## Screenshots

### Baseline (`none`)
![Baseline LunarLander](screenshots/none.jpg)

### Broken reward shaping
![Broken reward shaping](screenshots/broken.jpg)

### Fixed reward shaping
![Fixed reward shaping](screenshots/fixed.jpg)

### Mean reward comparison
![Mean reward chart](screenshots/04_mean_reward_comparison.png)

### Evaluation summary
![Evaluation results](screenshots/05_results_summary.png)

The first three images are frames extracted from the supplied simulation videos.
The last two are generated result graphics using the evaluation values above;
they are not terminal or GitHub screenshots.

## Run locally

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Put your `lander.py` file in the project directory. Train or record a model:

   ```bash
   python lander.py train none
   python lander.py video none
   ```

   Repeat with `broken` and `fixed`:

   ```bash
   python lander.py train broken
   python lander.py video broken

   python lander.py train fixed
   python lander.py video fixed
   ```

**Note:** Training takes time and the exact results may vary between runs.
The commands above assume the script accepts `train` and `video` commands and
uses the mode names shown.

## Repository contents

```text
AI_Lunar_Lander/
├── lander.py                 # Add your training script here
├── requirements.txt
├── README.md
└── screenshots/
    ├── none.jpg
    ├── broken.jpg
    ├── fixed.jpg
    ├── 04_mean_reward_comparison.png
    └── 05_results_summary.png
```

## Conclusion

This experiment shows why reward functions need to be designed carefully.
A reward that appears helpful can lead to unintended incentives, while a
modified reward may reduce the problem without necessarily beating the
original environment reward.
