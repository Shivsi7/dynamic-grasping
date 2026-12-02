"""(D+A) the policy behind a velocity-damper safety filter ("shield").

The policy (D) proposes, every policy step (0.1 s), the joint velocity its command should reach by the end of the
step (actions.py).  The shield replaces that velocity by the nearest one that satisfies (A)'s velocity-damper
constraints against the world as predicted over the next `horizon` seconds (reactive.py):

    min_{v, s}  |v - v_policy|^2 + rho1 sum(s) + rho2 |s|^2
    s.t.        a_i^T v + s_i >= -xi (phi_i - d_i) + vn_i      for every robot-world pair i closer than d_influence
                |v - v_0| <= a_max dt  (the step's acceleration limit),  |v| <= v_max,  damped joint limits,  s >= 0

so the filtered step is one the action processor can execute unchanged.  The policy's gripper command is passed
through, and gripper-object pairs are not constrained (collision.py), so the shield does not stop the grasp.  The
QP is (A)'s, solved with OSQP in a few milliseconds once per policy step; its wall time is measured like every
other controller's.  The filter is applied in evaluation only: the policy was trained without it.

    ctrl = ShieldedRLController("policies/ppo_b1300")
    run_episode(spec, ctrl)
"""

from __future__ import annotations

import os

import numpy as np
from pydrake.all import MathematicalProgram, OsqpSolver

from dyngrasp.controller import NQ, Command, RobotModel, RobotState
from dyngrasp.rl.controller import RLController
from dyngrasp.world import WorldModel


class ShieldedRLController(RLController):
    name = "rl_shield"

    def __init__(self, *args, d_safe: float | None = None, d_safe_env: float = 0.005, d_influence: float = 0.25,
                 xi: float | None = None, horizon: float | None = None, n_horizon: int = 3, **kwargs):
        super().__init__(*args, **kwargs)
        # Defaults chosen on scenarios/tune_mixed_s7000.yaml (the held-out generator at a new seed; 80 scenes, cluster,
        # real time): clearance 2 cm, rate 4/s, horizon 0.2 s gave 71 successes and 2 collisions against the plain
        # policy's 65 and 15.  (A)'s own 4 cm and 2/s turn most collisions into timeouts, because the policy's paths
        # pass about 3 cm from obstacles.  SHIELD_D / SHIELD_XI / SHIELD_H in the environment override them.
        self.d_safe = float(os.environ.get("SHIELD_D", 0.02)) if d_safe is None else d_safe
        self.xi = float(os.environ.get("SHIELD_XI", 4.0)) if xi is None else xi
        self.horizon = float(os.environ.get("SHIELD_H", 0.2)) if horizon is None else horizon
        self.d_safe_env, self.d_influence, self.n_horizon = d_safe_env, d_influence, n_horizon
        self.solver = OsqpSolver()
        self.n_active = 0
        self.changed = 0.0  # |v - v_policy| of the last policy step, in units of v_max
        self.n_filtered = 0  # policy steps in which the shield changed the action

    def reset(self, world: WorldModel, robot: RobotModel, state: RobotState) -> None:
        super().reset(world, robot, state)
        self.robot = robot
        self.cw = self.observer.cw  # the observer's collision world (the same predicted poses)
        self.cw.rows(state.q, state.t, self.d_influence)  # warm up the geometry engine and the solver
        self.filter(np.zeros(NQ + 1), state)  # outside the timed cycles
        self.n_filtered = 0

    def update(self, state: RobotState, world: WorldModel) -> Command:
        t = state.t
        info = None
        if t >= self._t_next - 1e-6:
            assert self.actor is not None, "the shield runs the trained policy only"
            self._t_step, self._t_next = t, t + self.env_cfg["dt"]
            self.state, self.obs = state, self.observer(state, self.proc.v)
            a = self.actor(self.obs)
            a = self.filter(a, state)
            self.proc.start(a)
            info = {"n_active": self.n_active, "changed": self.changed}
        k = round((t - self._t_step) / self.period) + 1
        cmd = Command(q=self.proc.q_at(k).copy(), gripper=self.proc.wsg)
        if info:
            cmd.info = info
        return cmd

    def filter(self, a: np.ndarray, state: RobotState) -> np.ndarray:
        """The policy's action with its joint part replaced by the shielded end-of-step velocity."""
        a = np.clip(np.asarray(a, float), -1.0, 1.0)
        proc = self.proc
        v0, dv_lim = proc.v, proc.a_max * proc.dt
        v_pol = v0 + np.clip(a[:NQ] * proc.v_max - v0, -dv_lim, dv_lim)  # what the processor would execute

        q, t = state.q, state.t
        rows = []
        for tau in t + np.linspace(0.0, self.horizon, self.n_horizon):
            rows += self.cw.rows(q, tau, self.d_influence)
        self.n_active = len(rows)
        if not rows:
            self.changed = 0.0
            return a

        prog = MathematicalProgram()
        v = prog.NewContinuousVariables(NQ, "v")
        prog.AddQuadraticCost(2 * np.eye(NQ), -2 * v_pol, v, is_convex=True)
        lo, hi = np.maximum(v0 - dv_lim, -proc.v_max), np.minimum(v0 + dv_lim, proc.v_max)
        margin, tau_j = 0.05, 0.2  # joint-limit damper as in (A)
        lo = np.maximum(lo, (self.robot.q_lower + margin - q) / tau_j)
        hi = np.minimum(hi, (self.robot.q_upper - margin - q) / tau_j)
        prog.AddBoundingBoxConstraint(np.minimum(lo, hi), np.maximum(lo, hi), v)
        m = len(rows)
        s = prog.NewContinuousVariables(m, "s")
        A = np.array([r.a for r in rows])
        d_s = np.array([self.d_safe if r.category == "obstacle" else self.d_safe_env for r in rows])
        lb = -self.xi * (np.array([r.phi for r in rows]) - d_s) + np.array([r.vn for r in rows])
        prog.AddLinearConstraint(np.hstack([A, np.eye(m)]), lb, np.full(m, np.inf), np.concatenate([v, s]))
        prog.AddBoundingBoxConstraint(0.0, np.inf, s)
        prog.AddQuadraticCost(2e3 * np.eye(m), 1e2 * np.ones(m), s, is_convex=True)
        result = self.solver.Solve(prog)
        if result.is_success():
            v_new = result.GetSolution(v)
        else:  # brake within the acceleration limit
            v_new = v0 + np.clip(-v0, -dv_lim, dv_lim)
        self.changed = float(np.linalg.norm((v_new - v_pol) / proc.v_max))
        if self.changed > 1e-6:
            self.n_filtered += 1
        out = a.copy()
        out[:NQ] = np.clip(v_new / proc.v_max, -1.0, 1.0)
        return out
