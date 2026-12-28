"""Kompaktes Trainingsskript für RoboMotion 1.3 (3D)."""

import torch
import torch.nn as nn
from torch.distributions import Normal

from env_3d import SimpleRobot3D


class Policy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, obs):
        mean = torch.tanh(self.net(obs))
        std = torch.exp(self.log_std.clamp(-2.0, 0.5))
        return Normal(mean, std)


def train(episodes: int = 120, lr: float = 3e-3, gamma: float = 0.99):
    env = SimpleRobot3D()
    policy = Policy(env.obs_dim, env.act_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for ep in range(1, episodes + 1):
        obs = env.reset()
        log_probs, rewards = [], []
        done = False

        while not done:
            obs_t = torch.as_tensor(obs).unsqueeze(0)
            dist = policy(obs_t)
            action = dist.sample()
            log_probs.append(dist.log_prob(action).sum())

            obs, reward, done, info = env.step(action.squeeze(0).detach().numpy())
            rewards.append(reward)

        # Discounted Returns berechnen
        returns = []
        g = 0.0
        for r in reversed(rewards):
            g = r + gamma * g
            returns.insert(0, g)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        loss = -torch.stack(log_probs).mul(returns_t).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if ep % 20 == 0 or ep == 1:
            print(f"Episode {ep:3d} | Reward: {sum(rewards):6.2f} | Distanz X: {info['x']:.2f} m")

    torch.save(policy.state_dict(), "policy_3d.pt")
    print("Fertig! Modell gespeichert als policy_3d.pt")


if __name__ == "__main__":
    train()
