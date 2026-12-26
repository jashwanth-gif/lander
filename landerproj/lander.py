import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

class Shaping(gym.Wrapper):
    def __init__(self, env, mode="none"):
        super().__init__(env)
        self.mode = mode

    def good(self, o):  # slow and upright
        return float(abs(o[2]) < 0.1 and abs(o[3]) < 0.1 and abs(o[4]) < 0.1)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.prev = self.good(obs)
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        now = self.good(obs)
        if self.mode == "broken":
            r += now
        elif self.mode == "fixed":
            r += now - self.prev - 0.05
        self.prev = now
        return obs, r, term, trunc, info

cmd, mode = sys.argv[1], sys.argv[2]
ENV = "LunarLander-v3"

if cmd == "train":
    env = make_vec_env(ENV, n_envs=16, wrapper_class=Shaping,
                       wrapper_kwargs={"mode": mode})
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=64, n_epochs=4,
                gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
                device="cpu", verbose=1)
    model.learn(300_000)
    model.save(f"ppo_{mode}")
    mean, std = evaluate_policy(model, Monitor(gym.make(ENV)), n_eval_episodes=20)
    print(f"{mode}: {mean:.1f} +/- {std:.1f}")
else:
    env = gym.wrappers.RecordVideo(gym.make(ENV, render_mode="rgb_array"),
                                   f"videos_{mode}",
                                   episode_trigger=lambda e: True)
    model = PPO.load(f"ppo_{mode}", device="cpu")
    for _ in range(3):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
    env.close()
