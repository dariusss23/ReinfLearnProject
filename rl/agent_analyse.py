"""Agentul "analyse": EXACT reteaua-stea din agent.py (calculator -> zona -> paznic),
cu o singura schimbare: fiecare calculator primeste 3 + TRACK_DIM numere in loc de 3
(memoria din rl/analyse_obs.py: alerte tinute minte + rezultatul lui Analyse).

Starea = starea din agent.py (STATE_DIM) + HostTracker.features() lipite la final.
PPO, masca, mesajele si ordinea actiunilor sunt cele din agent.py.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from rl.agent import (CARD, HOST_DIM, HOSTS_PER_ZONE, MAX_ZONES, NUM_AGENTS, STATE_DIM, ZONE_INFO_DIM,
                      PPOAgent, StarPolicyNet, StarTrunk, StarValueNet, average_of, build_state,
                      maximum_of, repeat_for_each_host, small_net, split_state)
from rl.analyse_obs import TRACK_DIM, TRACK_SIZE


def build_analyse_state(obs, agent_idx, tracker):
    """Starea din agent.py + memoria calculatoarelor."""
    return np.concatenate([build_state(obs, agent_idx), tracker.features()])


class AnalyseTrunk(StarTrunk):
    """StarTrunk din agent.py; host_net primeste in plus memoria fiecarui calculator."""

    def __init__(self):
        super().__init__()
        self.host_net = small_net(HOST_DIM + TRACK_DIM + ZONE_INFO_DIM, CARD)

    def forward(self, states, masks):
        B = states.shape[0]
        agent_idx, hosts, zone_info, host_exists, zone_used = split_state(states[:, :STATE_DIM], masks)
        memory = states[:, STATE_DIM:STATE_DIM + TRACK_SIZE].reshape(B, MAX_ZONES, HOSTS_PER_ZONE, TRACK_DIM)
        hosts = torch.cat([hosts, memory], dim=-1)          # singura diferenta fata de StarTrunk

        host_input = torch.cat([hosts, repeat_for_each_host(zone_info)], dim=-1)
        host_cards = self.host_net(host_input)

        hosts_average = average_of(host_cards, host_exists, dim=-2)
        hosts_maximum = maximum_of(host_cards, host_exists, dim=-2)
        zone_info_card = self.zone_info_net(zone_info)
        zone_cards = self.zone_net(torch.cat([hosts_average, hosts_maximum, zone_info_card], dim=-1))

        zones_average = average_of(zone_cards, zone_used, dim=-2)
        who_am_i = F.one_hot(agent_idx, NUM_AGENTS).float()
        agent_card = self.agent_net(torch.cat([zones_average, who_am_i], dim=-1))

        return agent_idx, host_cards, zone_cards, agent_card, zone_info


class AnalysePPOAgent(PPOAgent):
    """Acelasi PPO ca in agent.py; doar trunchiul retelelor e AnalyseTrunk."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.policy = StarPolicyNet()
        self.policy.trunk = AnalyseTrunk()
        self.value_fn = StarValueNet()
        self.value_fn.trunk = AnalyseTrunk()
        self.opt_policy = optim.Adam(self.policy.parameters(), lr=self.config["lr"])
        self.opt_value = optim.Adam(self.value_fn.parameters(), lr=self.config["lr"])
