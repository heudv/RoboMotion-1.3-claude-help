"""Training mit PPO (Proximal Policy Optimization) auf vielen Robotern gleichzeitig."""

import time

import numpy as np
import torch
from torch import nn

from .env import ACT_DIM, OBS_DIM, WalkEnv
from .policy import DEFAULT_MODEL


def network(out_dim):
    return nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(),
                         nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, out_dim))


class Normalizer:
    def __init__(self):
        self.mean, self.var, self.count = np.zeros(OBS_DIM), np.ones(OBS_DIM), 1e-4

    def update(self, x):
        total = self.count + len(x)
        delta = x.mean(0) - self.mean
        m2 = self.var * self.count + x.var(0) * len(x) + delta**2 * self.count * len(x) / total
        self.mean, self.var, self.count = self.mean + delta * len(x) / total, m2 / total, total

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-4), -5, 5).astype(np.float32)


def save(path, actor, norm):
    linear = [m for m in actor if isinstance(m, nn.Linear)]
    arrays = {f"w{i}": m.weight.detach().numpy() for i, m in enumerate(linear)}
    arrays.update({f"b{i}": m.bias.detach().numpy() for i, m in enumerate(linear)})
    np.savez_compressed(path, layers=len(linear), obs_mean=norm.mean.astype(np.float32),
                        obs_std=np.sqrt(norm.var + 1e-4).astype(np.float32), **arrays)


def train(iterations=400, robots=1024, horizon=24, out=DEFAULT_MODEL, seed=1, log=20):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Je ein Viertel unebener Boden, Rest eben
    envs = [WalkEnv(robots * 3 // 4, "flat", seed, training=True),
            WalkEnv(robots - robots * 3 // 4, "bumps", seed + 1, training=True)]
    cut = envs[0].n
    actor, critic = network(ACT_DIM), network(1)
    with torch.no_grad():
        actor[-1].weight *= 0.01  # Start: fast reines Trab-Muster
        actor[-1].bias.zero_()
    log_std = nn.Parameter(torch.full((ACT_DIM,), -1.2))
    params = [*actor.parameters(), *critic.parameters(), log_std]
    optimizer = torch.optim.Adam(params, lr=1e-3)
    norm = Normalizer()
    obs = np.concatenate([e.observe() for e in envs])
    start = time.time()

    for it in range(1, iterations + 1):
        O = np.zeros((horizon, robots, OBS_DIM), np.float32)
        A = np.zeros((horizon, robots, ACT_DIM), np.float32)
        LP, V, R, D = (np.zeros((horizon, robots), np.float32) for _ in range(4))
        falls = 0
        for t in range(horizon):
            x = norm(obs)
            with torch.no_grad():
                dist = torch.distributions.Normal(actor(torch.from_numpy(x)), log_std.exp())
                action = dist.sample()
                LP[t] = dist.log_prob(action).sum(1).numpy()
                V[t] = critic(torch.from_numpy(x)).squeeze(1).numpy()
            O[t], A[t] = obs, action.numpy()
            results = [envs[0].step(A[t, :cut]), envs[1].step(A[t, cut:])]
            obs, reward, done, fallen = (np.concatenate(p) for p in zip(*results))
            falls += int(fallen.sum())
            reward = reward * 0.1
            # Bei Zeitablauf (nicht Sturz) zählt der erwartete Rest weiter
            timeout = done & ~fallen
            if timeout.any():
                with torch.no_grad():
                    reward[timeout] += 0.99 * critic(torch.from_numpy(norm(obs[timeout]))).squeeze(1).numpy()
            R[t], D[t] = reward - 0.5 * fallen, done
            for e, part in zip(envs, (slice(0, cut), slice(cut, robots))):
                idx = np.nonzero(done[part])[0]
                if len(idx):
                    e.reset(idx)
                change = np.nonzero(rng.random(e.n) < 0.008)[0]  # neuer Befehl
                e.random_command(change)
                push = np.nonzero(rng.random(e.n) < 0.004)[0]    # Schubs
                e.sim.vel[push, :2] += rng.uniform(-0.4, 0.4, (len(push), 2))
            obs = np.concatenate([e.observe() for e in envs])

        with torch.no_grad():
            last = critic(torch.from_numpy(norm(obs))).squeeze(1).numpy()
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(horizon)):
            nxt = last if t == horizon - 1 else V[t + 1]
            delta = R[t] + 0.99 * nxt * (1 - D[t]) - V[t]
            gae = delta + 0.99 * 0.95 * (1 - D[t]) * gae
            adv[t] = gae
        returns = adv + V

        flat_obs = O.reshape(-1, OBS_DIM)
        x = torch.from_numpy(norm(flat_obs))
        norm.update(flat_obs)
        a = torch.from_numpy(A.reshape(-1, ACT_DIM))
        lp = torch.from_numpy(LP.reshape(-1))
        ad = torch.from_numpy(adv.reshape(-1))
        ad = (ad - ad.mean()) / (ad.std() + 1e-6)
        ret = torch.from_numpy(returns.reshape(-1))
        for _ in range(4):
            for batch in torch.randperm(len(x)).split(4096):
                dist = torch.distributions.Normal(actor(x[batch]), log_std.exp())
                ratio = torch.exp(dist.log_prob(a[batch]).sum(1) - lp[batch])
                policy_loss = -torch.min(ratio * ad[batch], ratio.clamp(0.8, 1.2) * ad[batch]).mean()
                value_loss = ((critic(x[batch]).squeeze(1) - ret[batch]) ** 2).mean()
                loss = policy_loss + value_loss - 0.004 * dist.entropy().sum(1).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
        with torch.no_grad():
            log_std.clamp_(-2.0, -0.7)

        if it % log == 0 or it == 1:
            print(f"Runde {it:4d}/{iterations} | Belohnung/Schritt {R.mean() * 10:5.2f} | "
                  f"Stürze {falls:4d} | {time.time() - start:5.0f} s", flush=True)
            save(out, actor, norm)
    save(out, actor, norm)
    print(f"Fertig. Modell gespeichert: {out}")
