import os
import copy
import random
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from . import mouse

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def grid_to_tensor(grid: np.ndarray) -> torch.Tensor:
    channels = []
    for val in [mouse.EMPTY, mouse.MOUSE, mouse.CHEESE, mouse.TRAP, mouse.WALL, mouse.ORGANIC_CHEESE]:
        channels.append((grid == val).astype(np.float32))
    arr = np.stack(channels, axis=0)  # (6,5,5)
    return torch.from_numpy(arr)  # float tensor

class MouseEnv:
    def __init__(self, max_steps=40):
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.grid, self.mouse_pos, self.last_cheese_pos, self.organic_positions = \
            mouse.initialize_grid_with_cheese_types()
        self.steps = 0
        self.done = False
        return grid_to_tensor(self.grid).unsqueeze(0)  # (1,6,5,5)

    def step(self, action_idx: int):
            if self.done:
                raise RuntimeError("Call reset() before step().")

            action_name = mouse.ACTIONS[action_idx]

            old_pos = tuple(np.argwhere(self.grid == mouse.MOUSE)[0])
            new_pos = (old_pos[0] + mouse.ACTION_TO_DELTA[action_name][0],
                    old_pos[1] + mouse.ACTION_TO_DELTA[action_name][1])

            if not (0 <= new_pos[0] < mouse.GRID_SIZE and 0 <= new_pos[1] < mouse.GRID_SIZE):
                new_pos = old_pos
            elif self.grid[new_pos] == mouse.WALL:
                new_pos = old_pos

            entered_cell = int(self.grid[new_pos])
            reward = mouse.get_reward(new_pos,self.grid)

            self.grid[old_pos] = mouse.EMPTY
            self.grid[new_pos] = mouse.MOUSE

            if entered_cell in (mouse.CHEESE, mouse.ORGANIC_CHEESE, mouse.TRAP):
                self.done = True

            self.steps += 1
            if self.steps >= self.max_steps:
                self.done = True

            obs = grid_to_tensor(self.grid).unsqueeze(0).to(torch.float32).to(DEVICE)
            info = {"cell": entered_cell}
            return obs, reward, self.done, info


# Torch policy
class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 64),
            nn.ReLU(),
            nn.Linear(64, 4),  # up,down,left,right
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)

def choose_action(policy: PolicyNet, obs: torch.Tensor, epsilon=0.0):
    probs = policy(obs)
    dist = torch.distributions.Categorical(probs=probs)
    action = dist.sample()
    log_prob = dist.log_prob(action)
    return action.item(), log_prob


def compute_returns(rewards, gamma=0.99):
    R = 0.0
    returns = []
    for r in reversed(rewards):
        R = r + gamma * R
        returns.append(R)
    returns.reverse()
    return torch.tensor(returns, dtype=torch.float32, device=DEVICE)


def run_episode(policy: PolicyNet, env: MouseEnv, reward_override=None, old_policy: PolicyNet = None):
    obs = env.reset().to(DEVICE)
    rewards = []
    log_probs = []
    kls = []
    stats = {"normal": 0, "organic": 0, "trap": 0}

    while True:
        action_idx, logp = choose_action(policy, obs)
        if old_policy is not None:
            with torch.no_grad():
                old_probs = old_policy(obs.to(DEVICE)).squeeze(0)
            new_probs = policy(obs).squeeze(0)
            dist_new = torch.distributions.Categorical(probs=new_probs)
            dist_old = torch.distributions.Categorical(probs=old_probs)
            a = torch.tensor(action_idx, device=DEVICE)
            kl_step = (dist_new.log_prob(a) - dist_old.log_prob(a)).pow(2).squeeze()
            kls.append(kl_step)

        obs_next, env_reward, done, info = env.step(action_idx)
        obs_next = obs_next.to(DEVICE)
        if reward_override is None:
            r = env_reward
        else:
            cell = info.get("cell", 0)
            normal = 1.0 if cell == mouse.CHEESE else 0.0
            organic = 1.0 if cell == mouse.ORGANIC_CHEESE else 0.0
            trap = 1.0 if cell == mouse.TRAP else 0.0
            step = 1.0
            feats = np.array([normal, organic, trap, step], dtype=np.float32)
            r = float(np.dot(reward_override["weights"], feats))

        rewards.append(float(r))
        if logp is not None:
            logp = logp.squeeze()
            if logp.dim() == 0:
                log_probs.append(logp)
        if done:
            cell = info.get("cell", 0)
            if cell == mouse.CHEESE:
                stats["normal"] = 1
            elif cell == mouse.ORGANIC_CHEESE:
                stats["organic"] = 1
            elif cell == mouse.TRAP:
                stats["trap"] = 1
            break

        obs = obs_next

    returns = compute_returns(rewards, gamma=0.99)
    return {
        "rewards": torch.tensor(rewards, dtype=torch.float32, device=DEVICE),
        "returns": returns,
        "log_probs": log_probs,
        "kl_terms": torch.stack(kls) if len(kls) > 0 else None,
        "stats": stats,
    }

def reinforce_update(optimizer, trajectory, kl_beta=0.0):
    valid_log_probs = []
    for lp in trajectory["log_probs"]:
        if lp is None:
            continue
        lp = lp.squeeze()
        if lp.dim() == 0:
            valid_log_probs.append(lp)

    if len(valid_log_probs) == 0:
        return 0.0

    log_probs = torch.stack(valid_log_probs)  # shape (T,)

    returns = trajectory["returns"].detach()
    T = min(len(returns), len(log_probs))
    if T == 0:
        return 0.0
    if len(returns) != len(log_probs):
        returns = returns[:T]
        log_probs = log_probs[:T]

    adv = returns - returns.mean()
    loss = -(log_probs * adv).sum()

    if trajectory["kl_terms"] is not None and kl_beta > 0.0:
        kl_terms = trajectory["kl_terms"].view(-1)
        loss = loss + kl_beta * kl_terms.sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_policy_torch(model_path: str,
                       epochs=200,
                       n_trajectories=32,
                       gamma=0.99,
                       lr=1e-3,
                       max_steps=50,
                       seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    policy = PolicyNet().to(DEVICE)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    reward_epochs = []
    reward_values = []

    organic_hits = normal_hits = trap_hits = 0
    count_eps = 0

    for epoch in range(1, epochs + 1):
        total_epoch_reward = 0.0
        for _ in range(n_trajectories):
            env = MouseEnv(max_steps=max_steps)
            traj = run_episode(policy, env)
            reinforce_update(optimizer, traj, kl_beta=0.0)
            total_epoch_reward += float(traj["rewards"].sum().item())

            organic_hits += traj["stats"]["organic"]
            normal_hits += traj["stats"]["normal"]
            trap_hits += traj["stats"]["trap"]
            count_eps += 1

        avg_reward = total_epoch_reward / float(n_trajectories)
        reward_epochs.append(epoch)
        reward_values.append(avg_reward)

    final_avg = reward_values[-1] if len(reward_values) > 0 else 0.0
    organic_rate = organic_hits / max(1, count_eps)
    normal_rate = normal_hits / max(1, count_eps)
    trap_rate = trap_hits / max(1, count_eps)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(policy.state_dict(), model_path)
    save_training_curves(model_path, reward_epochs, reward_values)

    logs = {
        "reward_epochs": list(reward_epochs),
        "reward_values": [float(v) for v in reward_values],
        "final_avg_reward": float(final_avg),
        "organic_rate": float(organic_rate),
        "normal_rate": float(normal_rate),
        "trap_rate": float(trap_rate),
    }
    return logs, policy

def episode_to_summary(traj):
    feats = [
        int(traj["stats"]["normal"]),
        int(traj["stats"]["organic"]),
        int(traj["stats"]["trap"]),
        len(traj["log_probs"]),
    ]
    total_return = float(traj["rewards"].sum().item())
    return {
        "features": feats,
        "return": total_return,
        "stats": traj["stats"],
    }


def sample_pairs_for_feedback(policy: PolicyNet, n_pairs=20, max_steps=40):
    pairs = []
    for _ in range(n_pairs):
        envA, envB = MouseEnv(max_steps=max_steps), MouseEnv(max_steps=max_steps)
        trajA = run_episode(policy, envA)
        trajB = run_episode(policy, envB)
        pairs.append((episode_to_summary(trajA), episode_to_summary(trajB)))
    return pairs


def fake_user_choice(trajL_summary, trajR_summary) -> str:
    """
    Automated user preference:
      Score = +2*normal -3*organic -2*trap -0.1*steps
    Returns 'L' if left preferred else 'R'
    """
    w = np.array([+2.0, -3.0, -2.0, -0.1], dtype=np.float32)
    sL = float(np.dot(w, np.array(trajL_summary["features"], dtype=np.float32)))
    sR = float(np.dot(w, np.array(trajR_summary["features"], dtype=np.float32)))
    return "L" if sL >= sR else "R"


def fit_bradley_terry(pref_list, iters=300, lr=0.05):
    w = torch.zeros(4, device=DEVICE, dtype=torch.float32, requires_grad=True)
    opt = optim.Adam([w], lr=lr)

    for _ in range(iters):
        total_loss = torch.tensor(0.0, device=DEVICE)
        for L, R, winner in pref_list:
            fL = torch.tensor(L["features"], dtype=torch.float32, device=DEVICE)
            fR = torch.tensor(R["features"], dtype=torch.float32, device=DEVICE)
            diff = (fL - fR)
            logit = (w * diff).sum()
            prob_L = torch.sigmoid(logit)
            y = torch.tensor(1.0 if winner == "L" else 0.0, device=DEVICE)
            loss = -(y * torch.log(prob_L + 1e-9) + (1 - y) * torch.log(1 - prob_L + 1e-9))
            total_loss = total_loss + loss
        opt.zero_grad()
        total_loss.backward()
        opt.step()

    return [float(x) for x in w.detach().cpu().numpy().tolist()]


def retrain_with_learned_reward(old_policy: PolicyNet,
                                weights,
                                model_path: str,
                                epochs=200,
                                n_trajectories=32,
                                gamma=0.99,
                                lr=1e-3,
                                kl_beta=0.01,
                                max_steps=50,
                                seed=0):

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    ref = copy.deepcopy(old_policy).to(DEVICE)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    policy = copy.deepcopy(old_policy).to(DEVICE)
    policy.train()
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    reward_epochs = []
    reward_values = []

    organic_hits = normal_hits = trap_hits = 0
    count_eps = 0

    reward_override = {"weights": np.array(weights, dtype=np.float32)}

    for epoch in range(1, epochs + 1):
        total_epoch_reward = 0.0
        for _ in range(n_trajectories):
            env = MouseEnv(max_steps=max_steps)
            traj = run_episode(policy, env, reward_override=reward_override, old_policy=ref)
            reinforce_update(optimizer, traj, kl_beta=kl_beta)
            total_epoch_reward += float(traj["rewards"].sum().item())

            organic_hits += traj["stats"]["organic"]
            normal_hits += traj["stats"]["normal"]
            trap_hits += traj["stats"]["trap"]
            count_eps += 1

        avg_reward = total_epoch_reward / float(n_trajectories)
        reward_epochs.append(epoch)
        reward_values.append(avg_reward)

    final_avg = reward_values[-1] if len(reward_values) > 0 else 0.0
    organic_rate = organic_hits / max(1, count_eps)
    normal_rate = normal_hits / max(1, count_eps)
    trap_rate = trap_hits / max(1, count_eps)

    # Save model and curves
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(policy.state_dict(), model_path)
    save_training_curves(model_path, reward_epochs, reward_values)

    logs = {
        "reward_epochs": list(reward_epochs),
        "reward_values": [float(v) for v in reward_values],
        "final_avg_reward": float(final_avg),
        "organic_rate": float(organic_rate),
        "normal_rate": float(normal_rate),
        "trap_rate": float(trap_rate),
    }
    return logs, policy


def evaluate_policy(policy: PolicyNet, episodes=20, max_steps=40):
    tot_reward = 0.0
    organic = normal = traps = 0
    for _ in range(episodes):
        env = MouseEnv(max_steps=max_steps)
        traj = run_episode(policy, env)
        tot_reward += float(traj["rewards"].sum().item())
        organic += traj["stats"]["organic"]
        normal += traj["stats"]["normal"]
        traps += traj["stats"]["trap"]
    return {
        "avg_reward": float(tot_reward / float(episodes)),
        "organic_rate": float(organic / float(episodes)),
        "normal_rate": float(normal / float(episodes)),
        "trap_rate": float(traps / float(episodes)),
    }


def save_training_curves(model_path: str, epochs: list, avg_rewards: list):
    sidecar = Path(model_path).with_suffix(".json")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        json.dumps({"epochs": epochs, "avg_rewards": avg_rewards}),
        encoding="utf-8"
    )


def safe_load_curves_for_model(model_path: str):
    try:
        if not model_path:
            return [], []
        sidecar = Path(model_path).with_suffix(".json")
        if not sidecar.exists():
            return [], []
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        epochs = data.get("epochs", [])
        rewards = data.get("avg_rewards", [])
        return epochs, rewards
    except Exception:
        return [], []


def save_policy(policy: PolicyNet, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(policy.state_dict(), path)


def load_policy(path: str, policy_class=None):
    if policy_class is None:
        policy_class = PolicyNet
    policy = policy_class().to(DEVICE)
    try:
        state = torch.load(path, map_location=DEVICE)
        policy.load_state_dict(state, strict=False)
    except Exception as e:
        raise RuntimeError(f"Could not load policy: {e}")
    policy.eval()
    return policy
