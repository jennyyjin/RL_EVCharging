"""PPO interface to CostEVChargingEnv: observation encoding, action space, training env, policy.

Observation (a flat float32 vector; built by `encode_obs` from the env's dict observation
alone, so training and evaluation use exactly the same features):

  per station i (54 stations, 4 features each)
    active_i        1 if an EV with remaining demand is plugged in, else 0
    demand_i        remaining demand / demand_scale (kWh), clipped to [0, 2]
    time_left_i     *estimated* periods to departure / time_scale, clipped to [-1, 2]
    laxity_i        (estimated periods left - periods needed at 32 A) / time_scale, clipped to
                    [-1, 2], where periods needed = demand / (32 A * kWh per A-period).
                    Laxity is computable from demand_i and time_left_i. We include it
                    because it is the quantity LLF sorts by, and it makes urgency explicit.
  global
    sin/cos of the time of day, and the fraction of the day elapsed       (3)
    latest known price / price_scale                                      (1)
    price forecast for the next 12 h, as hourly means / price_scale       (12)
    number of active EVs / number of stations                             (1)

Actual departures, future arrivals and realised future prices are never used.

Action: MultiDiscrete([5] * 54). The level a_i in {0..4} requests a_i/4 of the 32 A maximum,
i.e. {0, 8, 16, 24, 32} A, which are allowed pilots on both EVSE types. The env then applies
its usual projection (network limits, remaining demand) and feasible rounding, as for every
other policy.

Action masking (sb3-contrib MaskablePPO): an empty station may only choose level 0. Otherwise
the choices at 30-50 idle stations would add zero-signal terms to every policy gradient.

Reward: the env's cost reward, -(energy cost + unmet penalty), times `reward_scale`. This is a
constant rescaling for optimisation only. All reported metrics use unscaled dollars.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

N_LEVELS = 5
MAX_A = 32.0
KWH_PER_A_PERIOD = 208 * 5 / 60 / 1000  # = EVChargingEnv.A_PERS_TO_KWH (0.017333)


@dataclass(frozen=True)
class ObsConfig:
    demand_scale: float = 50.0     # kWh
    time_scale: float = 144.0      # 5-min periods (12 h)
    price_scale: float = 0.1       # $/kWh
    forecast_hours: int = 12

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> 'ObsConfig':
        return cls(**json.loads(Path(path).read_text()))


def obs_dim(n_stations: int, cfg: ObsConfig) -> int:
    return 4 * n_stations + 3 + 1 + cfg.forecast_hours + 1


def encode_obs(obs: dict, cfg: ObsConfig) -> np.ndarray:
    demand = np.asarray(obs['demands'], dtype=np.float64)
    est = np.asarray(obs['est_departures'], dtype=np.float64)
    active = (demand > 0).astype(np.float64)
    need = demand / (MAX_A * KWH_PER_A_PERIOD)
    per = np.stack([
        active,
        np.clip(demand / cfg.demand_scale, 0, 2),
        np.clip(est / cfg.time_scale, -1, 2) * active,
        np.clip((est - need) / cfg.time_scale, -1, 2) * active,
    ], axis=1).ravel()
    frac = float(obs['timestep'][0])
    ahead = np.asarray(obs['prices_ahead'], dtype=np.float64)
    steps_per_hour = 12
    hours = min(cfg.forecast_hours, len(ahead) // steps_per_hour)
    hourly = ahead[:hours * steps_per_hour].reshape(hours, steps_per_hour).mean(axis=1)
    if hours < cfg.forecast_hours:
        hourly = np.pad(hourly, (0, cfg.forecast_hours - hours), mode='edge')
    glob = np.concatenate([
        [np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac), frac],
        [float(obs['price'][0]) / cfg.price_scale],
        hourly / cfg.price_scale,
        [active.mean()],
    ])
    return np.clip(np.concatenate([per, glob]), -10, 10).astype(np.float32)


def action_mask(obs: dict) -> np.ndarray:
    """Flat boolean mask of length 54 * 5 for MultiDiscrete: idle stations may only pick 0."""
    active = np.asarray(obs['demands']) > 0
    m = np.ones((len(active), N_LEVELS), dtype=bool)
    m[~active, 1:] = False
    return m.ravel()


def levels_to_action(levels: np.ndarray) -> np.ndarray:
    return np.asarray(levels, dtype=np.float64) / (N_LEVELS - 1)


class TrainEnv(gym.Env):
    """Gym wrapper for training: samples a training day per episode, encodes obs, scales reward.

    One CostEVChargingEnv is reused across episodes. Its reset() rebuilds the network,
    sessions, simulator and price arrays, and tests/test_rl.py checks that a reused env
    replays a day exactly like a freshly built one.
    """
    metadata: dict = {}

    def __init__(self, make_cost_env, day_seeds: list[int], cfg: ObsConfig, reward_scale: float = 0.1,
                 sequential: bool = False):
        self.env = make_cost_env()
        self.day_seeds = list(day_seeds)
        self.cfg, self.reward_scale, self.sequential = cfg, reward_scale, sequential
        self._next = 0
        n = self.env.num_stations
        self.observation_space = gym.spaces.Box(-10, 10, shape=(obs_dim(n, cfg),), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete([N_LEVELS] * n)
        self._obs = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.sequential:  # deterministic sweep through the days (evaluation)
            day = self.day_seeds[self._next % len(self.day_seeds)]
            self._next += 1
        else:
            day = int(self.np_random.choice(self.day_seeds))
        self._obs, info = self.env.reset(seed=day)
        info = {'day_seed': day}
        return encode_obs(self._obs, self.cfg), info

    def step(self, action):
        self._obs, r, term, trunc, info = self.env.step(levels_to_action(action))
        out = {}
        if term or trunc:
            cb = info['cost_breakdown']
            out = {'energy_cost_usd': cb['energy_cost'], 'unmet_kwh': cb['unmet_kwh_at_departure'],
                   'total_cost_usd': cb['energy_cost'] + cb['unmet_penalty']}
        return encode_obs(self._obs, self.cfg), float(r) * self.reward_scale, term, trunc, out

    def action_masks(self) -> np.ndarray:  # used by MaskablePPO
        return action_mask(self._obs)


class PPOPolicy:
    """Evaluation wrapper for scripts/run_experiment.py: deterministic action of a trained model."""

    def __init__(self, env, model_dir: str | Path, checkpoint: str = 'best_model.zip'):
        from sb3_contrib import MaskablePPO
        from evcharge.prices import PRICE_MODELS
        model_dir = Path(model_dir)
        self.env = env
        self.cfg = ObsConfig.load(model_dir / 'obs_config.json')
        train = json.loads((model_dir / 'train_config.json').read_text())['args']
        # the evaluation env must be the task the model was trained (and selected) on
        mismatches = {k: (want, got) for k, want, got in [
            ('price model', PRICE_MODELS[train['price']].name, env.price_model.name),
            ('unmet penalty', float(train['unmet_penalty']), float(env.unmet_penalty)),
            ('price forecast steps', int(train['price_forecast_steps']), int(env.price_forecast_steps)),
            ('rounding', 'feasible', env.rounding),
        ] if want != got}
        if mismatches:
            raise ValueError(f'{model_dir}: evaluation env differs from training (trained, eval): {mismatches}')
        self.model = MaskablePPO.load(model_dir / checkpoint, device='cpu')
        if self.model.num_timesteps <= 0:
            raise ValueError(f'{model_dir / checkpoint} is an untrained policy')
        self.num_timesteps = int(self.model.num_timesteps)
        assert self.model.observation_space.shape == (obs_dim(env.num_stations, self.cfg),)

    def get_action(self, observation: dict) -> np.ndarray:
        x = encode_obs(observation, self.cfg)
        levels, _ = self.model.predict(x, deterministic=True, action_masks=action_mask(observation))
        return levels_to_action(levels)


# ---------------------------------------------------------------------------------------------
# Parameter-shared ("per-charger") policy architecture
# ---------------------------------------------------------------------------------------------
# A flat MLP maps the whole 233-dim observation to 54 x 5 logits and must learn each charger's
# behaviour separately from one scalar reward. Chargers are interchangeable, so here ONE small
# network scores every charger from [that charger's 4 features, the 17 global features]. Every
# active charger at every step trains the same weights, and the policy is permutation-equivariant
# over chargers. The critic embeds each charger the same way, then pools the active ones (mean and
# max) with the global features into the state value.


class SharedStationExtractor(nn.Module):
    def __init__(self, features_dim: int, n_stations: int, station_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.n, self.k = n_stations, station_dim
        self.g = features_dim - n_stations * station_dim
        assert self.g > 0, 'observation layout does not match encode_obs'
        inp = self.k + self.g
        self.actor = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.critic_station = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.critic_head = nn.Sequential(nn.Linear(2 * hidden + self.g, hidden), nn.Tanh())
        self.hidden = hidden
        self.latent_dim_pi = n_stations * hidden
        self.latent_dim_vf = hidden

    def _split(self, x):
        b = x.shape[0]
        st = x[:, :self.n * self.k].reshape(b, self.n, self.k)
        gl = x[:, self.n * self.k:]
        return st, gl, th.cat([st, gl.unsqueeze(1).expand(b, self.n, self.g)], dim=-1)

    def forward_actor(self, x):
        _, _, inp = self._split(x)
        return self.actor(inp).reshape(x.shape[0], -1)

    def forward_critic(self, x):
        st, gl, inp = self._split(x)
        h = self.critic_station(inp)                       # (B, n, hidden)
        active = st[..., :1]                               # feature 0 = active flag
        n_act = active.sum(dim=1)                          # (B, 1)
        mean = (h * active).sum(dim=1) / n_act.clamp(min=1.0)
        mx = (h * active - (1 - active) * 1e3).max(dim=1).values
        mx = th.where(n_act > 0, mx, th.zeros_like(mx))
        return self.critic_head(th.cat([mean, mx, gl], dim=-1))

    def forward(self, x):
        return self.forward_actor(x), self.forward_critic(x)

class SharedHead(nn.Module):
    """Same linear map hidden -> N_LEVELS logits for every charger."""
    def __init__(self, n_stations: int, hidden: int):
        super().__init__()
        self.n, self.hidden = n_stations, hidden
        self.lin = nn.Linear(hidden, N_LEVELS)

    def forward(self, latent):
        return self.lin(latent.reshape(latent.shape[0], self.n, self.hidden)).reshape(latent.shape[0], -1)

class SharedStationPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, n_stations: int = 54, hidden: int = 64, **kwargs):
        self.n_stations, self.hidden = n_stations, hidden  # needed by _build, which super() calls
        kwargs.pop('net_arch', None)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SharedStationExtractor(self.features_dim, self.n_stations, hidden=self.hidden)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)  # builds a flat action_net, which we replace
        self.action_net = SharedHead(self.n_stations, self.hidden)
        if self.ortho_init:
            self.action_net.apply(lambda m: self.init_weights(m, gain=0.01))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def output_bias(policy):
    """The (…, N_LEVELS)-shaped logit bias of either architecture, for the greedy initialisation."""
    head = policy.action_net
    return (head.lin.bias if hasattr(head, 'lin') else head.bias).view(-1, N_LEVELS)
