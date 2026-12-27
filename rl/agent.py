import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from rl.observations import (GLOBAL_ACTIONS, HOST_ACTIONS, HOST_DIM, HOSTS_PER_ZONE, MAX_ZONES, NUM_AGENTS,
                             NUM_SUBNETS, TRACK_DIM, TRAFFIC_ACTIONS, ZONE_INFO_DIM,
                             split_state, to_environment_order)


# ============================================================
# Neural Networks
# ============================================================
def small_net(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 64),
        nn.ReLU(),
        nn.Linear(64, outputs)
    )


class StarTrunk(nn.Module):
    # partea comuna a celor doua retele: calculator -> zona -> paznic
    # fiecare calculator, zona si paznic este descris de 64 de numere
    def __init__(self, memory=True):
        super().__init__()
        self.memory = memory
        host_dim = HOST_DIM + TRACK_DIM if memory else HOST_DIM

        self.host_net = small_net(host_dim + ZONE_INFO_DIM, 64)
        self.zone_info_net = small_net(ZONE_INFO_DIM, 64)
        self.zone_net = small_net(3 * 64, 64)
        self.agent_net = small_net(64 + NUM_AGENTS, 64)

    def forward(self, states, masks):
        agent_idx, hosts, zone_info, host_exists, zone_used = split_state(states, masks, self.memory)
        host_exists = host_exists.unsqueeze(-1).float()
        zone_used = zone_used.unsqueeze(-1).float()

        # 1) fiecare calculator, impreuna cu informatiile despre zona lui
        zone_info_per_host = zone_info.unsqueeze(2).expand(-1, -1, HOSTS_PER_ZONE, -1)
        hosts = torch.relu(self.host_net(torch.cat([hosts, zone_info_per_host], dim=-1)))

        # 2) fiecare zona = media si maximul calculatoarelor care exista + informatiile zonei
        hosts_mean = (hosts * host_exists).sum(dim=2) / host_exists.sum(dim=2).clamp(min=1)
        hosts_max = (hosts * host_exists).max(dim=2).values
        zone_card = torch.relu(self.zone_info_net(zone_info))
        zones = torch.relu(self.zone_net(torch.cat([hosts_mean, hosts_max, zone_card], dim=-1)))

        # 3) paznicul = media zonelor lui + numarul lui (one-hot)
        zones_mean = (zones * zone_used).sum(dim=1) / zone_used.sum(dim=1).clamp(min=1)
        who_am_i = F.one_hot(agent_idx, NUM_AGENTS).float()
        agent = torch.relu(self.agent_net(torch.cat([zones_mean, who_am_i], dim=-1)))

        return agent_idx, hosts, zones, agent, zone_info


class PolicyNet(nn.Module):
    def __init__(self, memory=True):
        super().__init__()
        self.trunk = StarTrunk(memory)
        self.host_head = small_net(3 * 64, len(HOST_ACTIONS))
        self.traffic_head = small_net(2 * 64 + ZONE_INFO_DIM, len(TRAFFIC_ACTIONS) * NUM_SUBNETS)
        self.global_head = small_net(64, len(GLOBAL_ACTIONS))

    def forward(self, states, masks):
        agent_idx, hosts, zones, agent, zone_info = self.trunk(states, masks)
        agent_per_zone = agent.unsqueeze(1).expand(-1, MAX_ZONES, -1)

        # actiuni pe calculatoare: Analyse, Remove, Restore, DeployDecoy
        zone_and_agent = torch.cat([zones, agent_per_zone], dim=-1)
        zone_and_agent = zone_and_agent.unsqueeze(2).expand(-1, -1, HOSTS_PER_ZONE, -1)
        host_scores = self.host_head(torch.cat([hosts, zone_and_agent], dim=-1))

        # actiuni pe zone: permite / blocheaza traficul
        traffic_scores = self.traffic_head(torch.cat([zones, zone_info, agent_per_zone], dim=-1))

        # actiuni generale: Monitor, Sleep
        global_scores = self.global_head(agent)

        return to_environment_order(agent_idx, host_scores, traffic_scores, global_scores)

    def get_dist(self, states, masks):
        # actiunile interzise primesc scorul -inf, deci probabilitatea 0
        logits = self.forward(states, masks).masked_fill(~masks, float("-inf"))
        return torch.distributions.Categorical(logits=logits)


class ValueNet(nn.Module):
    def __init__(self, memory=True):
        super().__init__()
        self.trunk = StarTrunk(memory)
        self.head = small_net(64, 1)

    def forward(self, states, masks):
        _, _, _, agent, _ = self.trunk(states, masks)
        return self.head(agent)


# ============================================================
# PPO Agent
# ============================================================
class PPOAgent:
    def __init__(self,
                 gamma=0.99,
                 lam=0.95,
                 clip_eps=0.2,
                 lr=3e-4,
                 train_iters=10,
                 minibatch_size=256,
                 memory=True):      # False = modelele vechi, fara memoria calculatoarelor

        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.train_iters = train_iters
        self.minibatch_size = minibatch_size
        self.memory = memory

        self.policy = PolicyNet(memory)
        self.value_fn = ValueNet(memory)

        self.opt_policy = optim.Adam(self.policy.parameters(), lr=lr)
        self.opt_value = optim.Adam(self.value_fn.parameters(), lr=lr)


    # ----------------------------------------------------------
    # Action selection
    # ----------------------------------------------------------
    def act(self, state, mask, deterministic=False):
        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        m = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)
        with torch.no_grad():
            dist = self.policy.get_dist(s, m)
            if deterministic:
                action = dist.probs.argmax(dim=-1)  # cea mai probabila actiune
            else:
                action = dist.sample()
            logp = dist.log_prob(action)
            value = self.value_fn(s, m)

        return action.item(), logp.item(), value.item()


    # ----------------------------------------------------------
    # GAE computation
    # ----------------------------------------------------------
    def compute_gae(self, rewards, values, next_value, dones, durations):
        values = values + [next_value]
        advantages = []
        gae = 0

        for t in reversed(range(len(rewards))):
            # o actiune poate dura mai multi pasi (Restore = 5), deci folosim gamma ** durata
            gamma = self.gamma ** durations[t]
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        return torch.tensor(advantages, dtype=torch.float32), torch.tensor(returns, dtype=torch.float32)


    # ----------------------------------------------------------
    # PPO update
    # ----------------------------------------------------------
    def train(self, obs, masks, actions, logp_old, advantages, returns):
        dataset_size = len(obs)
        policy_losses, value_losses = [], []

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.train_iters):
            idx = np.random.permutation(dataset_size)

            for start in range(0, dataset_size, self.minibatch_size):
                batch_idx = idx[start:start + self.minibatch_size]

                b_obs = obs[batch_idx]
                b_masks = masks[batch_idx]
                b_actions = actions[batch_idx]
                b_logp_old = logp_old[batch_idx]
                b_adv = advantages[batch_idx]
                b_returns = returns[batch_idx]

                # New log probabilities
                dist = self.policy.get_dist(b_obs, b_masks)

                new_logp = dist.log_prob(b_actions)
                ratio = torch.exp(new_logp - b_logp_old)
                clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)

                # Policy loss
                policy_loss = -torch.min(ratio * b_adv, clipped * b_adv).mean()

                # Value loss
                value_pred = self.value_fn(b_obs, b_masks).squeeze(-1)
                value_loss = (b_returns - value_pred).pow(2).mean()

                # Optimize
                self.opt_policy.zero_grad()
                policy_loss.backward()
                self.opt_policy.step()

                self.opt_value.zero_grad()
                value_loss.backward()
                self.opt_value.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())

        return np.mean(policy_losses), np.mean(value_losses)


    # ----------------------------------------------------------
    # Salvare / incarcare model
    # ----------------------------------------------------------
    def save(self, path):
        torch.save({
            "policy": self.policy.state_dict(),
            "value_fn": self.value_fn.state_dict()
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(checkpoint["policy"])
        self.value_fn.load_state_dict(checkpoint["value_fn"])
