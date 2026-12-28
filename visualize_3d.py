"""Speichert die 3D-Laufbahn des trainierten Roboters als Bild."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from env_3d import SimpleRobot3D
from train import Policy


def main():
    env = SimpleRobot3D()
    policy = Policy(env.obs_dim, env.act_dim)
    policy.load_state_dict(torch.load("policy_3d.pt", map_location="cpu", weights_only=True))
    policy.eval()

    obs = env.reset()
    path = [env.pos.copy()]
    done = False

    with torch.no_grad():
        while not done:
            dist = policy(torch.as_tensor(obs).unsqueeze(0))
            action = dist.mean.squeeze(0).numpy()
            obs, _, done, _ = env.step(action)
            path.append(env.pos.copy())

    path = np.array(path)
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(path[:, 0], path[:, 1], path[:, 2], color="#2563eb", linewidth=2, label="Roboter-Pfad")
    ax.scatter(path[0, 0], path[0, 1], path[0, 2], color="green", s=50, label="Start")
    ax.scatter(path[-1, 0], path[-1, 1], path[-1, 2], color="red", s=50, label="Ende")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("RoboMotion 1.3 – 3D Trajectory")
    ax.legend()
    plt.tight_layout()
    plt.savefig("trajectory_3d.png", dpi=150)
    print("3D-Plot gespeichert als trajectory_3d.png")


if __name__ == "__main__":
    main()
