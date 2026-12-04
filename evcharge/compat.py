"""Compatibility shims for SustainGym 0.1.7. Import this before any sustaingym module.

1. ``ray`` stub. ``sustaingym.algorithms.base`` imports
   ``ray.rllib.algorithms.algorithm.Algorithm``, but only uses it as a type hint
   for ``RLLibAlgorithm``, which we never use. A tiny stub module lets the
   Greedy/MPC baselines import without installing Ray. If the real Ray is
   installed, the stub is not used.

2. Solver hook. SustainGym routes every convex solve, both the environment's
   action projection and the MPC baseline, through
   ``sustaingym.envs.utils.solve_mosek``. That function calls MOSEK, and on
   ``cp.SolverError`` falls back to ECOS. Two problems with it:
     * a missing MOSEK license raises ``mosek.Error``, not ``cp.SolverError``,
       so the fallback never runs;
     * ECOS is not installed with cvxpy>=1.6, and an infeasible result drops
       into ``pdb.set_trace()``.
   ``install_solver(name)`` replaces it with a function that makes the same
   ``prob.solve`` call with the chosen solver (MOSEK by default, with the same
   ``warm_start=True`` argument as upstream). It also counts solves and
   non-optimal statuses, and raises instead of entering pdb. The optimization
   problems themselves, meaning their variables, objectives and constraints,
   are not modified.
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field

import cvxpy as cp


def _install_ray_stub() -> None:
    try:
        import ray.rllib.algorithms.algorithm  # noqa: F401
        return
    except ImportError:
        pass
    for name in ['ray', 'ray.rllib', 'ray.rllib.algorithms']:
        sys.modules.setdefault(name, types.ModuleType(name))
    mod = types.ModuleType('ray.rllib.algorithms.algorithm')
    mod.Algorithm = object  # type: ignore[attr-defined]
    sys.modules['ray.rllib.algorithms.algorithm'] = mod


_install_ray_stub()


@dataclass
class SolverStats:
    solver: str = 'MOSEK'
    n_solves: int = 0
    n_non_optimal: int = 0
    statuses: dict[str, int] = field(default_factory=dict)

    def reset(self) -> None:
        self.n_solves = 0
        self.n_non_optimal = 0
        self.statuses = {}


STATS = SolverStats()


def _solve(prob: cp.Problem, verbose: int = 0) -> None:
    kwargs = {'warm_start': True} if STATS.solver == 'MOSEK' else {}
    prob.solve(solver=STATS.solver, **kwargs)
    STATS.n_solves += 1
    STATS.statuses[prob.status] = STATS.statuses.get(prob.status, 0) + 1
    if prob.status != cp.OPTIMAL:
        STATS.n_non_optimal += 1
    if prob.status in (cp.INFEASIBLE, cp.UNBOUNDED, cp.INFEASIBLE_INACCURATE,
                       cp.UNBOUNDED_INACCURATE) or prob.status is None:
        raise RuntimeError(f'{STATS.solver} returned status {prob.status!r}')


def install_solver(name: str = 'MOSEK') -> None:
    """Route all SustainGym EV solves through ``name`` (a cvxpy solver name)."""
    name = name.upper()
    if name not in cp.installed_solvers():
        raise RuntimeError(f'Solver {name} not installed; have {cp.installed_solvers()}')
    if name == 'MOSEK':
        check_mosek_license()
    STATS.solver = name
    import sustaingym.envs.utils as U
    import sustaingym.envs.evcharging.env as E
    import sustaingym.algorithms.evcharging.baselines as B
    # baselines.py and env.py bind the function at import, so patch every reference.
    U.solve_mosek = E.solve_mosek = B.solve_mosek = _solve


def default_solver() -> str:
    """MOSEK if it is installed *and* licensed, else CLARABEL (free, bundled with cvxpy)."""
    if 'MOSEK' in cp.installed_solvers():
        try:
            check_mosek_license()
            return 'MOSEK'
        except RuntimeError:
            pass
    return 'CLARABEL'


def check_mosek_license() -> None:
    """Fail fast, with a clear message, if MOSEK cannot find a license. Never prints the license."""
    x = cp.Variable(1)
    try:
        cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0]).solve(solver=cp.MOSEK)
    except Exception as e:  # mosek.Error is not a cp.SolverError
        raise RuntimeError(
            'MOSEK is installed but could not solve a trivial problem '
            '(usually: no license at ~/mosek/mosek.lic). '
            'Use --solver CLARABEL to run with a free solver instead.\n'
            f'Original error: {str(e).splitlines()[0][:200]}') from None
