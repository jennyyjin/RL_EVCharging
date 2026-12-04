#!/usr/bin/env python
"""Train a MaskablePPO charging policy on the training days, selecting checkpoints on validation days.

Pipeline
  1. Training env: evcharge.rl.TrainEnv around CostEVChargingEnv. Each episode is one training
     day (evcharge/splits.py, May-June 2019), sampled uniformly, with the chosen price model and
     unmet penalty. --n-envs copies run in parallel processes.
  2. Every --eval-every timesteps, the deterministic policy is run on ALL validation days
     (July 2019). Mean total cost (energy cost + unmet penalty, in dollars) is logged to
     val_curve.csv, and the checkpoint with the lowest mean total cost is saved as
     best_model.zip (its step count goes to best_checkpoint.json). The untrained policy is
     also evaluated once, as the row with checkpoint='init', but it is never eligible for
     best_model: with the greedy initialisation it *is* greedy, and selecting it would report
     greedy as "PPO". Test days (August) are never touched here.
  3. Final test evaluation is done separately, by scripts/run_experiment.py --policies ppo
     --ppo-model <out>. It uses the same runner, checks and metrics as every baseline.

Discounting: gamma = 1 by default. Episodes are a fixed 288 steps, and the reported metric is the
undiscounted daily cost. With gamma < 1, the unmet penalty, which arrives at departure hours
after the charging decision, would be discounted relative to energy cost, so PPO would optimise
a smaller penalty than the one it is evaluated on.

Initialisation (--greedy-init-bias). The policy head starts with near-zero weights, so its
initial action distribution is set by the output bias. Adding b to the logit of the top rate
level makes the initial policy close to greedy (P(32 A) = e^b / (e^b + 4); b=2 gives 0.65),
a strong baseline, instead of uniform-random rates that strand most EVs. PPO then learns
when deferring is worth the risk. b=0 recovers the standard initialisation.

Outputs in --out: best_model.zip, final_model.zip, obs_config.json, train_config.json,
val_curve.csv, monitor.csv (training episodes; reward is scaled, but the dollar metrics
energy_cost_usd / unmet_kwh / total_cost_usd are unscaled).

Example:
    python scripts/train_ppo.py --arch shared --price caiso --unmet-penalty 1.0 --timesteps 1500000 \\
        --n-envs 6 --n-steps 1152 --batch-size 1152 --lr 1e-4 --eval-every 150000 --seed 0 \\
        --solver CLARABEL --out results/ppo/shared_caiso_lam1_seed0
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shlex
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from evcharge import compat  # noqa: E402  (must precede sustaingym imports)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def make_cost_env(price: str, unmet_penalty: float, forecast_steps: int):
    from sustaingym.envs.evcharging import RealTraceGenerator
    from evcharge.env import CostEVChargingEnv
    from evcharge.prices import PRICE_MODELS
    from evcharge.splits import PERIOD
    gen = RealTraceGenerator('caltech', PERIOD, sequential=True, seed=0)
    return CostEVChargingEnv(gen, PRICE_MODELS[price](), price_forecast_steps=forecast_steps,
                             unmet_penalty=unmet_penalty, rounding='feasible')


def build_train_env(solver: str, price: str, unmet_penalty: float, forecast_steps: int,
                    day_seeds: list[int], cfg_dict: dict, reward_scale: float, sequential: bool = False):
    """Top-level (picklable) factory; runs inside each subprocess."""
    warnings.filterwarnings('ignore')
    compat.install_solver(solver)
    import torch
    torch.set_num_threads(1)
    from evcharge.rl import ObsConfig, TrainEnv
    return TrainEnv(functools.partial(make_cost_env, price, unmet_penalty, forecast_steps),
                    day_seeds, ObsConfig(**cfg_dict), reward_scale=reward_scale, sequential=sequential)


def _mask_check_wrapper():
    from stable_baselines3.common.vec_env import VecEnvWrapper

    class MaskCheckWrapper(VecEnvWrapper):
        """Answers MaskablePPO's per-rollout get_attr('action_masks') existence check locally.

        Without it, SubprocVecEnv pickles the bound method, i.e. the whole TrainEnv (cvxpy
        problems included), and the worker crashes. The masks themselves are still fetched
        from the workers via env_method('action_masks').
        """
        def get_attr(self, attr_name, indices=None):
            if attr_name == 'action_masks':
                return [True] * len(self._get_indices(indices))
            return self.venv.get_attr(attr_name, indices)

        def reset(self):
            return self.venv.reset()

        def step_wait(self):
            return self.venv.step_wait()

    return MaskCheckWrapper


def evaluate(model, env, n_days: int) -> dict:
    """Deterministic rollout over n_days days of a sequential TrainEnv; unscaled dollar metrics."""
    rows = []
    for _ in range(n_days):
        obs, info = env.reset()
        day, done = info['day_seed'], False
        while not done:
            act, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            obs, _, term, trunc, out = env.step(act)
            done = term or trunc
        rows.append({'day_seed': day, **out})
    df = pd.DataFrame(rows)
    return {'val_total_cost_usd': df.total_cost_usd.mean(), 'val_energy_cost_usd': df.energy_cost_usd.mean(),
            'val_unmet_kwh': df.unmet_kwh.mean(), 'n_days': len(df)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--price', default='caiso', choices=['caiso', 'tou'])
    p.add_argument('--unmet-penalty', type=float, default=1.0)
    p.add_argument('--price-forecast-steps', type=int, default=144)
    p.add_argument('--timesteps', type=int, default=1_500_000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--solver', default='CLARABEL')
    p.add_argument('--eval-every', type=int, default=100_000, help='timesteps between validation runs')
    p.add_argument('--reward-scale', type=float, default=0.1)
    p.add_argument('--greedy-init-bias', type=float, default=2.0)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--n-steps', type=int, default=576, help='rollout steps per env per update (2 days)')
    p.add_argument('--batch-size', type=int, default=576)
    p.add_argument('--n-epochs', type=int, default=10)
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--clip-range', type=float, default=0.2)
    p.add_argument('--ent-coef', type=float, default=0.0)
    p.add_argument('--arch', choices=['shared', 'mlp'], default='shared',
                   help='shared: one network scores every charger (evcharge.rl.SharedStationPolicy); '
                        'mlp: flat MLP over the whole observation (SB3 default)')
    p.add_argument('--hidden', type=int, default=64, help='shared: per-charger hidden width')
    p.add_argument('--net', type=int, nargs='+', default=[256, 256], help='mlp: hidden layer sizes')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    warnings.filterwarnings('ignore')
    compat.install_solver(args.solver)
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from evcharge.rl import ObsConfig, SharedStationPolicy, output_bias
    MaskCheckWrapper = _mask_check_wrapper()
    from evcharge.splits import split_seeds

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ObsConfig()
    cfg.save(out / 'obs_config.json')
    train_days, val_days = split_seeds('train'), split_seeds('val')
    common = dict(solver=args.solver, price=args.price, unmet_penalty=args.unmet_penalty,
                  forecast_steps=args.price_forecast_steps, cfg_dict=cfg.__dict__,
                  reward_scale=args.reward_scale)

    os.environ.setdefault('PYTHONWARNINGS', 'ignore')  # spawned workers re-import acnportal
    venv = SubprocVecEnv([functools.partial(build_train_env, day_seeds=train_days, **common)
                          for _ in range(args.n_envs)], start_method='spawn')
    venv = MaskCheckWrapper(VecMonitor(venv, filename=str(out / 'monitor.csv'),
                                       info_keywords=('total_cost_usd', 'energy_cost_usd', 'unmet_kwh')))
    venv.seed(args.seed)
    val_env = build_train_env(day_seeds=val_days, sequential=True, **common)

    if args.arch == 'shared':
        policy, policy_kwargs = SharedStationPolicy, {'n_stations': 54, 'hidden': args.hidden}
    else:
        policy, policy_kwargs = 'MlpPolicy', {'net_arch': {'pi': args.net, 'vf': args.net}}
    model = MaskablePPO(
        policy, venv, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size,
        n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range,
        ent_coef=args.ent_coef, policy_kwargs=policy_kwargs, seed=args.seed, device='cpu', verbose=0)
    with torch.no_grad():  # bias of the top rate level (32 A), for every charger
        output_bias(model.policy)[:, -1] += args.greedy_init_bias

    config = {'args': vars(args), 'command': shlex.join(['python'] + sys.argv),
              'utc_time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'train_days': train_days, 'val_days': val_days, 'obs_config': cfg.__dict__}
    (out / 'train_config.json').write_text(json.dumps(config, indent=2))

    class Validation(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval, self.best, self.rows, self.t0 = args.eval_every, np.inf, [], time.time()

        def _on_training_start(self) -> None:
            self._evaluate(init=True)  # reference only (= greedy under the greedy init)

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                self._evaluate()
            return True

        def _on_training_end(self) -> None:
            if not self.rows or self.rows[-1]['timesteps'] != self.num_timesteps:
                self._evaluate()

        def _evaluate(self, init: bool = False) -> None:
            m = evaluate(self.model, val_env, len(val_days))
            m.update(timesteps=self.num_timesteps, wall_s=time.time() - self.t0,
                     checkpoint='init' if init else 'trained')
            self.rows.append(m)
            pd.DataFrame(self.rows).to_csv(out / 'val_curve.csv', index=False)
            tag = '  (init reference)' if init else ''
            if not init and m['val_total_cost_usd'] < self.best:
                self.best = m['val_total_cost_usd']
                self.model.save(out / 'best_model.zip')
                (out / 'best_checkpoint.json').write_text(json.dumps(
                    {'timesteps': int(self.num_timesteps), 'val_total_cost_usd': float(self.best)}, indent=2))
                tag = '  (best)'
            print(f"[{m['timesteps']:>9d} steps, {m['wall_s'] / 60:5.1f} min] val total cost "
                  f"${m['val_total_cost_usd']:.2f}/day  energy ${m['val_energy_cost_usd']:.2f}  "
                  f"unmet {m['val_unmet_kwh']:.1f} kWh{tag}", flush=True)

    model.learn(total_timesteps=args.timesteps, callback=Validation())
    model.save(out / 'final_model.zip')
    venv.close()
    print(f'Saved models and logs to {out}/')


if __name__ == '__main__':
    main()
