"""(C) Hybrid: IK grasp poses, refined with space-time trajectory optimization.

Shortly before the object comes within reach (t_enter - lead_time) the controller

1. finds a collision-free hover pose and the grasp below it by inverse
   kinematics against the predicted obstacles, at the grasp time nearest the
   target's closest approach to the robot (0.5 s steps outward; if none has
   both, 0.1 s steps around the two that came nearest) that has both;
2. optimises the approach with Drake's `KinematicTrajectoryOptimization`: a
   cubic B-spline q(s), s in [0, 1], with free duration T and time
   t = t0 + s T, that
     * starts at rest at the current configuration,
     * ends at the grasp pose of the object *at t0 + T*, moving with it,
     * passes the hover pose above the object and comes straight down,
     * keeps a minimum distance >= d_safe from the obstacles (and d_safe_env
       from the cart, the floor and the target) at sample times t0 + s_k T,
   minimising duration plus path energy.  The constraints are "space-time":
   where the object and the obstacles are at sample k depends on T, and the
   gradients include that dependence (Drake's
   MinimumDistanceLowerBoundConstraint is evaluated on the full kinematic
   plant, whose obstacle/cart joints move with t);
3. optimises the close, lift and hold the same way, with a fixed duration
   from the grasp to the end of the scene (`_plan_hold`): start in the
   approach's end state, move with the object while the gripper closes, be at
   least `lift_height` above the grasp from `close_time + lift_time` on, keep
   clear of the obstacles, the cart and the floor, end at rest; minimise path
   energy, with a lower acceleration limit than the approach;
4. sends hold-still + approach + close/lift/hold as one `JointTrajectory`,
   sampled every 5 ms by the wrapper; it holds its last pose afterwards.

The initial guess for the approach is straight joint-space lines to the IK
hover and grasp poses (they may cut through obstacles: they only have to end
at a valid grasp), then to those of the earliest grasp time that has both (a
short initial guess).  If they do not give a plan, the same via a collision-free
configuration halfway to the hover pose: the nearest (IK, obstacles where they
are then) to the straight line's midpoint, then to `n_random_seeds` random
configurations around it (each joint moved by up to `random_spread` rad; one
fewer with the earliest grasp's seed); then
straight lines to the IK poses of the next grasp times, up to `n_ik_seeds` in
all.  The first seed that gives a feasible approach and hold is kept.  With
`n_workers` > 1 the seeds run in parallel processes, each sends its plan,
then refines it (SNOPT at `refine_tol` from that solution) until the deadline,
and the lowest-cost plan sent by then is kept.

Planning time costs simulated time (the harness's measured latency), so the
plan starts `plan_budget` s after the controller starts computing it: (C)
plans that much ahead and holds still until then.  A plan that takes longer
than its budget arrives after it should have started, the wrapper rejects it,
and (C) plans again with a budget of 1.5x that time.  With perfect prediction
the plan stays valid, so there is no replanning.  If no seed gives a plan, the
arm stays where it is and (C) plans again on the next update, as long as a
grasp is still possible (t0 < t_exit - exit_margin), differently: fresh random
vias, grasp times not tried yet first, and the vias to the earliest grasp time
(those up to t0 + 5 s first).  Only a plan that was found raises the budget.

While parked, (C) checks whether holding still breaks the clearance before a
grasp plan could move the arm (or ever, once no plan was found).  If so it
dodges: a clearance-only optimisation from rest to the end of the scene, with
minimum path energy (`_dodge`).  A grasp plan then starts from the dodge's
state at t0.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import time
import weakref
from multiprocessing.connection import wait

import numpy as np
from pydrake.all import (
    AutoDiffXd,
    BsplineTrajectory,
    InverseKinematics,
    KinematicTrajectoryOptimization,
    MinimumDistanceLowerBoundConstraint,
    RigidTransform,
    RotationMatrix,
    SnoptSolver,
    Solve,
)
from pydrake.autodiffutils import ExtractGradient, ExtractValue, InitializeAutoDiff

from dyngrasp.collision import CollisionWorld
from dyngrasp.controller import (
    NQ,
    WSG_CLOSED,
    WSG_OPEN,
    Command,
    Controller,
    RobotModel,
    RobotState,
)
from dyngrasp.trajectory import JointTrajectory
from dyngrasp.world import WorldModel


_with_workers = weakref.WeakSet()  # HybridControllers whose seed workers are running


def _value(x) -> float:
    return x.value() if isinstance(x, AutoDiffXd) else float(x)


def _vee(R) -> np.ndarray:
    """sin(angle) * axis of a rotation matrix (zero iff R = I near the identity)."""
    return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


class HybridController(Controller):
    name = "hybrid"
    # The station's iiwa driver differentiates the position command every 5 ms (its velocity reference);
    # a command that only changes every 10 ms makes that reference alternate between 2v and 0, and the
    # torque on the shoulder joints chatter between its limits.  Commanding at 5 ms keeps it smooth.
    period = 0.005

    def __init__(
        self,
        n_control_points: int = 12,
        n_collision_samples: int = 30,
        d_safe: float = 0.04,
        d_safe_env: float = 0.005,
        hover: float = 0.10,
        lead_time: float = 1.0,
        v_scale: float = 0.6,
        plan_budget: float = 2.0,
        energy_weight: float = 0.1,
        accel_limit: float = 4.0,
        n_ik_seeds: int = 3,
        n_random_seeds: int = 3,
        random_spread: float = 1.0,
        close_time: float = 0.4,
        lift_height: float = 0.10,
        lift_time: float = 0.6,
        hold_accel_limit: float = 2.0,
        hold_knot_spacing: float = 0.5,
        hold_sample_spacing: float = 0.4,
        n_workers: int = 4,
        optimality_tol: float = 0.1,
        dodge_sample_spacing: float = 0.1,
        refine_tol: float = 1e-2,
        exit_margin: float = 1.2,
        wall_scale: float = 1.0,
    ):
        self._kwargs = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.n_control_points = n_control_points
        self.n_collision_samples = n_collision_samples
        self.d_safe, self.d_safe_env = d_safe, d_safe_env
        self.hover, self.lead_time, self.v_scale = hover, lead_time, v_scale
        self.plan_budget = plan_budget
        self.energy_weight = energy_weight
        self.accel_limit = accel_limit
        self.n_ik_seeds, self.n_random_seeds, self.random_spread = n_ik_seeds, n_random_seeds, random_spread
        self.close_time, self.lift_height, self.lift_time = close_time, lift_height, lift_time
        self.hold_accel_limit = hold_accel_limit
        self.hold_knot_spacing, self.hold_sample_spacing = hold_knot_spacing, hold_sample_spacing
        self.n_workers = n_workers  # > 1: try the seeds in parallel, in that many processes
        # SNOPT's major optimality tolerance: most of a tight solve is spent polishing a plan that is already
        # feasible (pillar_and_blocker: 3.3 s at 1e-3, 0.45 s at 1e-1, nearly the same path)
        self.optimality_tol = optimality_tol
        self.dodge_sample_spacing = dodge_sample_spacing
        # a loose solve can stop at a feasible but poor plan (mix_0009's hold swung the arm around): it is re-solved
        # from its solution at refine_tol; inline if that likely fits in the time left, or, in a seed worker, after
        # sending the loose plan (C) keeps the best it has at the deadline
        self.refine_tol = refine_tol
        self.refine_inline = True  # (False in a seed worker)
        self.exit_margin = exit_margin  # grasp at least this long before the target leaves reach (close + lift: 1 s)
        # Wall-clock compute per second of budget (as STRRTConfig.wall_scale): 1 = this machine in real time; 1/k models
        # hardware k times slower when the harness charges compute_scale=k (the plan still arrives at t0 as expected).
        self.wall_scale = wall_scale
        self.deadline = np.inf  # wall time (time.time()) by which the plan being computed is needed
        self._workers = []
        self.solver = SnoptSolver()

    # ---- episode ------------------------------------------------------------
    def reset(self, world: WorldModel, robot: RobotModel, state: RobotState):
        self.world, self.robot = world, robot
        self.cw = cw = CollisionWorld(world.spec, world)

        def min_distance(groups):
            return [
                MinimumDistanceLowerBoundConstraint(cw.plant, bound, cw.plant_context(cw.context(cats)))
                for cats, bound in groups
                if any(cw._geoms[c] for c in cats)
            ]

        obstacles = (("obstacle",), self.d_safe)
        self.min_distance = min_distance([obstacles, (("cart", "floor", "target"), self.d_safe_env)])
        self.min_distance_held = min_distance([obstacles, (("cart", "floor"), self.d_safe_env)])  # object in hand
        self.v_obj = world.target_velocity(world.t_enter)
        self.plant_ad = robot.plant.ToAutoDiffXd()
        self.ctx_ad = self.plant_ad.CreateDefaultContext()
        self.G_ad = self.plant_ad.GetFrameByName("body", self.plant_ad.GetModelInstanceByName("wsg"))
        self.phase = "wait"
        self.budget = self.plan_budget
        self.traj = None  # approach: BsplineTrajectory on [0, T], started at self.t0
        self.hold_traj = None  # close, lift, hold: on [0, D], started at self.t0 + T
        self.sent = None  # the JointTrajectory sent to the wrapper
        self._hit = None  # (parked q, first time holding it is unsafe)
        self.attempt, self.tried = 0, set()  # plans that found nothing so far, and their seeds' grasp times
        self.solve_log: list[dict] = []
        self.close()
        if self.n_workers > 1 and not mp.current_process().daemon:  # (a daemon process cannot have children)
            for c in list(_with_workers):  # one episode's workers at a time: stop those of any episode not closed
                c.close()
            _with_workers.add(self)
            ctx = mp.get_context("spawn")
            for _ in range(self.n_workers):
                conn, child = ctx.Pipe()
                p = ctx.Process(target=_seed_worker, args=(child, world.spec, self._kwargs, world_kwargs(world)), daemon=True)
                p.start()
                self._workers.append((p, conn))
            for _, conn in self._workers:  # set up before the episode starts, so it costs no simulated time
                conn.recv()
            self._task = 0

    def close(self):
        """Stop the seed workers (the harness calls this when the episode ends)."""
        for p, conn in self._workers:
            p.terminate()
            p.join()
            conn.close()
        self._workers = []
        _with_workers.discard(self)

    def __del__(self):
        self.close()

    def update(self, state: RobotState, world: WorldModel) -> Command:
        t = state.t
        if self.phase == "track" and state.trajectory is not self.sent:  # arrived late: rejected
            self.phase = "wait"
        if self.phase in ("track", "hold"):
            self.phase = "track" if t < self.t0 + self.T else "hold"
            return Command(trajectory=self.sent, info={"phase": self.phase})
        moving = state.trajectory  # a dodge being executed (None: parked at q_cmd)
        t_plan = world.t_enter - self.lead_time - self.budget  # when the grasp plan is computed
        if moving is None:
            t_go = max(t, t_plan) + self.budget if self.phase == "wait" else np.inf  # when a grasp plan could move it
            t_hit = self._parked_hit(state.q_cmd, t)
            if t_hit is not None and t + 0.1 < t_hit <= t_go:  # staying put gets hit first: dodge
                budget = min(self.plan_budget, 0.5 * (t_hit - t))
                self.deadline = time.time() + budget * self.wall_scale - 0.05
                info, dodge = self._dodge(t, t + budget, state.q_cmd)
                if dodge is not None:
                    return Command(trajectory=dodge, info={"phase": "dodge", "t_hit": t_hit, **info})
                self._hit = (self._hit[0], None)  # no dodge found: carry on as if it were safe
        stay = Command(q=state.q_cmd, gripper=WSG_OPEN) if moving is None else Command(trajectory=moving)
        stay.info = {"phase": self.phase}
        if self.phase == "no_plan" or t < t_plan:
            return stay
        tic = time.perf_counter()
        t0 = t + self.budget
        if self.phase == "retry" and t0 >= world.t_exit - self.exit_margin:  # too late to grasp
            self.phase = stay.info["phase"] = "no_plan"
            return stay
        self.deadline = time.time() + self.budget * self.wall_scale - 0.05
        q0, v0 = (state.q_cmd, np.zeros(NQ)) if moving is None else (moving.value(t0), moving.velocity(t0))
        self._used, self._fine = set(), False  # the seeds' grasp times, whether the fine search ran (_ik_grasps)
        info, plan = self._first_plan(t, t0, q0, v0, moving) if t0 < world.t_exit - self.exit_margin else ({"ok": False}, None)
        info.update(budget=self.budget, attempt=self.attempt, fine=self._fine)
        if plan is None:  # stay parked (or dodging) and plan again on the next update
            self.phase, self.attempt = "retry", self.attempt + 1
            self.tried |= self._used
            stay.info = {"phase": "retry", **info}
            return stay
        self.budget = max(self.budget, 1.5 * (time.perf_counter() - tic) / self.wall_scale)  # (a failed plan sent nothing to be late)
        self.phase, self.sent, self.t0, self.T = "track", plan, t0, info["T"]
        return Command(trajectory=self.sent, info={"phase": "track", **info})

    def _joint_trajectory(self, t, q0) -> JointTrajectory:
        """Hold q0 from t to t0, then the approach (gripper open), then close, lift and hold (closed)."""
        T, D, dt = self.traj.end_time(), self.hold_traj.end_time(), self.period
        s1, s2 = np.arange(0.0, T, dt), np.append(np.arange(0.0, D, dt), D)
        ts = np.concatenate([[t], self.t0 + s1, self.t0 + T + s2])
        qs = np.vstack([q0, *(self.traj.value(x).ravel() for x in s1), *(self.hold_traj.value(x).ravel() for x in s2)])
        gripper = np.concatenate([np.full(1 + len(s1), WSG_OPEN), np.full(len(s2), WSG_CLOSED)])
        return JointTrajectory(ts, qs, gripper)

    # ---- planning ---------------------------------------------------------------
    def _first_plan(self, t, t0, q0, v0, prefix=None):
        """(info, JointTrajectory or None): the first seed that gives a feasible approach and hold, from (q0, v0)
        at t0; before t0 the trajectory `prefix` (a dodge being executed) or, if None, holding q0."""
        tic = time.perf_counter()
        grasps = self._ik_grasps(t0, q0)
        first = next(grasps, None)
        info, plan = {}, None
        if first is not None:
            info, plan = self._run_seeds(t, t0, q0, v0, self._first_seeds(t0, q0, first))
            if plan is None:  # straight lines to the IK grasps of the next grasp times
                later = (("ik_later", g, None) for g in itertools.islice(grasps, self.n_ik_seeds - 1))
                info, plan = self._run_seeds(t, t0, q0, v0, later)
        if plan is not None and prefix is not None:
            k = plan.t >= t0 - 1e-9
            plan = JointTrajectory.concatenate([prefix.slice_until(t0), JointTrajectory(plan.t[k], plan.q[k], plan.gripper[k])])
        return {**info, "ok": plan is not None, "plan_ms": 1e3 * (time.perf_counter() - tic)}, plan

    def _first_seeds(self, t0, q0, grasp):
        """Straight lines to the first IK grasp and to the earliest one (if at another time: short initial guesses
        solve where long ones may not); then the same via the nearest collision-free configuration, halfway to the
        hover pose, to the straight line's midpoint, and to random configurations around it (one fewer if the
        earliest was a seed)."""
        yield "ik", grasp, None
        early, n_random = next(self._ik_grasps(t0, q0, earliest=True), None), self.n_random_seeds
        if early is not None and not np.isclose(early[1], grasp[1]):
            yield "ik_early", early, None
            n_random -= 1
            if self.attempt:  # a retry: the vias to the earliest grasp too (short initial guesses)
                grasp = early
        t_d, _, q_h, _ = grasp
        t_mid, mid = 0.5 * (t0 + t_d), 0.5 * (q0 + q_h)
        rng, lo, hi = np.random.default_rng(self.attempt), self.robot.q_lower + 0.05, self.robot.q_upper - 0.05
        for k in range(1 + n_random):
            target = mid if k == 0 else np.clip(mid + rng.uniform(-1, 1, NQ) * self.random_spread, lo, hi)
            via = self._ik(t_mid, None, target)
            if via is not None and not (k == 0 and np.allclose(via, mid, atol=1e-3)):  # (midpoint already free)
                yield ("ik_via" if k == 0 else "random_via"), grasp, via

    def _run_seeds(self, t, t0, q0, v0, seeds):
        """(info, JointTrajectory) of the first seed with a feasible plan, in order; or, with workers, of the
        lowest-cost plan they have sent (loose ones, then refined) when all are done or, once one is feasible, at
        the deadline; (info of the last, None) if none."""
        info, k = {}, 0
        if not self._workers:
            for k, seed in enumerate(seeds, 1):
                info, plan = next(self._try_seed(t, t0, q0, v0, self.deadline, *seed))
                if plan is not None:
                    return {**info, "tries": k}, plan
            return {**info, "tries": k}, None
        self._task += 1
        seeds = list(seeds)
        for k, seed in enumerate(seeds):
            self._workers[k % len(self._workers)][1].send((self._task, t, t0, q0, v0, self.deadline, *seed))
        done, best = 0, None
        while done < len(seeds) and (best is None or time.time() < self.deadline):
            for conn in wait([c for _, c in self._workers], None if best is None else max(self.deadline - time.time(), 0.0)):
                task, i, plan = conn.recv()
                if task != self._task:  # a seed of an earlier plan, still running when that one was found
                    continue
                if i is None:  # that seed is done
                    done += 1
                    continue
                info = {**i, "tries": done + 1}
                if plan is not None and (best is None or info["cost"] < best[0]["cost"]):
                    best = info, plan
        return best or ({**info, "tries": done}, None)

    def _try_seed(self, t, t0, q0, v0, deadline, name, grasp, via):
        """Yields (info, JointTrajectory or None): approach and hold from one seed, needed by `deadline` (wall time);
        then, until the deadline, the feasible ones of: the hold re-solved from that one at refine_tol, and the
        approach so re-solved with its hold."""
        self.deadline = deadline
        ts, qs, self.t_descend = self._path(t0, q0, *grasp, q_via=via)
        r = self._plan(t0, q0, v0, ts, qs)
        if not r["ok"]:
            yield {**r, "seed": name}, None
            return

        def result(r, h):
            info = {**r, "seed": name, "ok": h["ok"], "hold_ms": h["solve_ms"], "cost": r["cost"] + h["cost"],
                    "refined": [r["refined"], h["refined"]]}
            return info, self._joint_trajectory(t, q0) if h["ok"] else None

        h = self._plan_hold()
        yield result(r, h)
        if not h["ok"] or time.time() > deadline:
            return
        h2 = self._plan_hold(warm=True)
        if h2["ok"]:
            yield result(r, h2)
        if time.time() > deadline:
            return
        r = self._plan(t0, q0, v0, ts, qs, warm=True)
        h = self._plan_hold(warm=True) if r["ok"] else {"ok": False}
        if h["ok"]:
            yield result(r, h)

    def _ik_grasps(self, t0, q0, earliest=False, n_tries=6, descend_time=0.6):
        """Yields (t_d, t_g, q_h, q_g): IK hover pose at t_d and grasp at t_g, for each grasp time that has both: 0.5 s
        apart, outward from the target's closest approach to the robot (earlier first), where the arm reaches it best;
        or, if `earliest`, from the earliest upward (those up to t0 + 5 s first); in either order, those tried in an
        earlier plan that found nothing after the others. If none has both, the same at 0.1 and 0.2 s around the two
        grasp times whose IK came nearest (lowest `_ik_miss` of the failed IK, over their attempts), nearest first."""
        world, rng = self.world, np.random.default_rng(self.attempt)
        lo, hi = max(world.t_enter, t0 + 1.0), world.t_exit - self.exit_margin
        t_c = np.clip(world.t_closest, lo, hi)
        times = np.concatenate([np.arange(t_c, lo - 1e-9, -0.5), np.arange(t_c + 0.5, hi + 1e-9, 0.5)])
        tried = lambda x: round(x, 6) in self.tried
        times = sorted(times, key=lambda x: (x > t0 + 5, tried(x), x) if earliest else (tried(x), abs(x - t_c), x))
        miss = {}

        def grasp(t_g):
            t_d, best = t_g - descend_time, None
            miss[t_g] = np.inf
            for k in range(n_tries):  # first from q0, then from random configurations; keep the nearest
                q_g = self._ik(t_g, world.grasp_pose(t_g), q0 if k == 0 else rng.uniform(self.robot.q_lower, self.robot.q_upper))
                q_h = None if q_g is None else self._ik(t_d, self._pose(t_d, self.hover), q_g)
                if q_h is None:
                    miss[t_g] = min(miss[t_g], self._ik_miss)
                    continue
                travel = np.max(np.abs(q_h - q0) / self.robot.v_limits)  # whether it is reachable in time: the optimiser's call
                if best is None or travel < best[0]:
                    best = (travel, q_h, q_g)
            if best is None:
                return None
            self._used.add(round(t_g, 6))
            return t_d, t_g, best[1], best[2]

        found = False
        for t_g in times:
            if (g := grasp(t_g)) is not None:
                found = True
                yield g
        if found:
            return
        self._fine = True
        for t in sorted(miss, key=miss.get)[:2]:  # (0.5 s apart: no time is tried twice)
            for t_g in (t - 0.1, t + 0.1, t - 0.2, t + 0.2):
                if lo - 1e-9 <= t_g <= hi + 1e-9 and (g := grasp(t_g)) is not None:
                    yield g

    @staticmethod
    def _path(t0, q0, t_d, t_g, q_h, q_g, q_via=None):
        """(ts, qs, t_d): straight joint-space lines q0 -> (q_via halfway to t_d) -> q_h at t_d -> q_g at t_g."""
        knots = [(t0, q0), (t_d, q_h), (t_g, q_g)]
        if q_via is not None:
            knots.insert(1, (0.5 * (t0 + t_d), q_via))
        kt, kq = np.array([k[0] for k in knots]), np.array([k[1] for k in knots])
        ts = np.linspace(t0, t_g, 40)
        return ts, np.array([np.interp(ts, kt, kq[:, j]) for j in range(NQ)]).T, t_d

    def _pose(self, t, dz=0.0) -> RigidTransform:
        X = self.world.grasp_pose(t)
        return RigidTransform(X.rotation(), X.translation() + [0, 0, dz])

    def _ik(self, t, X, q_guess):
        """iiwa q with the gripper at X (or, if X is None, nearest to q_guess) and >= d_safe + 1 cm from the
        obstacles where they are at t (None if not found; then `_ik_miss`: how far the solver's last iterate is from
        that, gripper position error + 0.1 m/rad x orientation error + clearance shortfall [m])."""
        cw, plant = self.cw, self.cw.plant
        ctx = cw.context(("obstacle",))
        cw.set_time(ctx, t, q_guess)
        pc = cw.plant_context(ctx)
        ik = InverseKinematics(plant, pc)
        q, prog = ik.q(), ik.get_mutable_prog()
        x = plant.GetPositions(pc)
        world_joints = np.ones(len(x), bool)
        world_joints[cw.iiwa_q : cw.iiwa_q + NQ] = False
        prog.AddBoundingBoxConstraint(x[world_joints], x[world_joints], q[world_joints])
        if X is None:  # the nearest collision-free configuration to q_guess
            prog.AddQuadraticErrorCost(np.eye(NQ), q_guess, q[cw.iiwa_q : cw.iiwa_q + NQ])
        else:
            G = plant.GetFrameByName("body", cw.kin.wsg)
            ik.AddPositionConstraint(G, np.zeros(3), plant.world_frame(), X.translation() - 0.003, X.translation() + 0.003)
            ik.AddOrientationConstraint(G, RotationMatrix(), plant.world_frame(), X.rotation(), 0.01)
        ik.AddMinimumDistanceLowerBoundConstraint(self.d_safe + 0.01, 0.2)
        result = Solve(prog, x)
        sol = result.GetSolution(q)
        if result.is_success():
            return sol[cw.iiwa_q : cw.iiwa_q + NQ]
        plant.SetPositions(pc, sol)
        qo = cw.scene_graph.get_query_output_port().Eval(cw.scene_graph.GetMyContextFromRoot(ctx))
        d = min((p.distance for p in qo.ComputeSignedDistancePairwiseClosestPoints(self.d_safe + 0.01)), default=np.inf)
        self._ik_miss = max(0.0, self.d_safe + 0.01 - d)
        if X is not None:
            E = X.inverse() @ G.CalcPoseInWorld(pc)
            self._ik_miss += np.linalg.norm(E.translation()) + 0.1 * E.rotation().ToAngleAxis().angle()
        return None

    def _plan(self, t0, q0, v0, guess_ts, guess_qs, warm=False) -> dict:
        """Approach: from (q0, v0) at t0 to the grasp, seeded with the joint path (guess_ts, guess_qs); or, if `warm`,
        the same problem re-solved from the last approach at refine_tol."""
        tic = time.perf_counter()
        world = self.world
        T_lo = max(world.t_enter - t0, 0.3)
        T_hi = world.t_exit - self.exit_margin - t0
        T_guess = self.traj.end_time() if warm else float(np.clip(guess_ts[-1] - t0, T_lo, T_hi))
        s_descend = float(np.clip((self.t_descend - t0) / T_guess, 0.3, 0.9))

        trajopt, P, T, w, dw = self._trajopt(self.n_control_points, self.accel_limit)
        prog = trajopt.get_mutable_prog()
        trajopt.AddDurationCost(1.0)
        trajopt.AddPathEnergyCost(self.energy_weight)
        trajopt.AddDurationConstraint(T_lo, T_hi)
        trajopt.AddPathPositionConstraint(q0, q0, 0.0)
        if np.any(v0):  # dodging: start at its velocity (dq/dt = q'(s) / T)
            self._add(prog, lambda q, qd, t: qd, v0, v0, 0.0, P, T, w, dw, t0)
        else:
            trajopt.AddPathVelocityConstraint(np.zeros(NQ), np.zeros(NQ), 0.0)

        def at_grasp(q, qd, t):
            _, V = self._ee(q, qd)
            return np.concatenate([self._pose_error(q, qd, t), V.rotational(), V.translational() - self.v_obj])

        def at_hover(q, qd, t):
            return self._pose_error(q, qd, t, self.hover)

        def above_grasp(q, qd, t):
            X, _ = self._ee(q, qd)
            return X.translation() - self._grasp_target(t)[0]

        tol_p, tol_r, tol_v = 0.005, 0.02, 0.02
        tol = np.array([tol_p] * 3 + [tol_r] * 3 + [tol_r] * 3 + [tol_v] * 3)
        self._add(prog, at_grasp, -tol, tol, 1.0, P, T, w, dw, t0)
        self._add(prog, at_hover, -tol[:6] * 2, tol[:6] * 2, s_descend, P, T, w, dw, t0)
        for s in np.linspace(s_descend, 1.0, 5)[1:-1]:  # straight down onto the object
            self._add(prog, above_grasp, [-0.015, -0.015, 0.0], [0.015, 0.015, self.hover + 0.02], s, P, T, w, dw, t0)
        for s in np.linspace(0.0, 1.0, self.n_collision_samples + 1)[1:]:
            for c in self.min_distance:
                self._add(prog, self._clearance(c), c.lower_bound(), c.upper_bound(), s, P, T, w, dw, t0)

        if warm:
            self._guess_from(prog, P, T, w, self.traj, T_guess)
        else:
            self._guess(prog, P, T, w, (guess_ts - t0) / T_guess, guess_qs, T_guess)
        result, info = self._solve(prog, T, tic, reserve=0.5, warm=warm)  # (leave time for the hold)
        info.update(t0=t0, T_guess=T_guess)
        if info["ok"]:
            self.traj = trajopt.ReconstructTrajectory(result)
            self.traj_dot = self.traj.MakeDerivative()
            self.t0 = t0
            self.t_descend = t0 + s_descend * self.traj.end_time()
        return info

    def _plan_hold(self, warm=False) -> dict:
        """Close, lift and hold until the end of the scene, from the approach's end state at t_g = t0 + T; if `warm`,
        solved at refine_tol from the last hold."""
        tic = time.perf_counter()
        T = self.traj.end_time()
        t_g = self.t0 + T
        q_T, v_T = self.traj.value(T).ravel(), self.traj_dot.value(T).ravel()
        t_up = self.close_time + self.lift_time
        D = max(self.world.duration - t_g, t_up + 0.5)

        trajopt, P, Td, w, dw = self._trajopt(int(np.ceil(D / self.hold_knot_spacing)) + 3, self.hold_accel_limit)
        prog = trajopt.get_mutable_prog()
        trajopt.AddPathEnergyCost(1.0)
        trajopt.AddDurationConstraint(D, D)
        trajopt.AddPathPositionConstraint(q_T, q_T, 0.0)
        trajopt.AddPathVelocityConstraint(v_T * D, v_T * D, 0.0)  # d/ds = D d/dt
        trajopt.AddPathVelocityConstraint(np.zeros(NQ), np.zeros(NQ), 1.0)

        tol = np.array([0.005] * 3 + [0.02] * 3)
        for tk in np.linspace(0.0, self.close_time, 3)[1:]:  # closing: moving with the object
            self._add(prog, self._pose_error, -tol, tol, tk / D, P, Td, w, dw, t_g)
        z_lift = self.world.grasp_pose(t_g).translation()[2] + self.lift_height

        def height(q, qd, t):
            return self._ee(q, qd)[0].translation()[2:]

        for tk in np.arange(t_up, D + 1e-9, self.hold_sample_spacing):  # lifted, and kept there
            self._add(prog, height, [z_lift], [np.inf], tk / D, P, Td, w, dw, t_g)
        for tk in np.arange(self.close_time, D + 1e-9, self.hold_sample_spacing):
            for c in self.min_distance_held:
                self._add(prog, self._clearance(c), c.lower_bound(), c.upper_bound(), tk / D, P, Td, w, dw, t_g)

        if warm:
            self._guess_from(prog, P, Td, w, self.hold_traj, D)
        else:  # move with the object, then straight up, then stay (IK poses where they exist)
            t_c = t_g + self.close_time
            q_c = self._ik(t_c, self._pose(t_c), q_T)
            q_c = q_T + v_T * self.close_time if q_c is None else q_c
            q_l = self._ik(t_g + t_up, self._pose(t_c, self.lift_height), q_c)
            q_l = q_c if q_l is None else q_l
            self._guess(prog, P, Td, w, np.array([0.0, self.close_time, t_up, D]) / D, np.array([q_T, q_c, q_l, q_l]), D)
        result, info = self._solve(prog, Td, tic, warm=warm)
        info.update(t0=t_g, hold=True)
        if info["ok"]:
            self.hold_traj = trajopt.ReconstructTrajectory(result)
        return info

    def _parked_hit(self, q, t):
        """First time >= t (0.05 s steps) at which holding q still breaks the clearance; None if never in the scene."""
        if self._hit is None or not np.array_equal(self._hit[0], q):
            cw, x_s, hit = self.cw, slice(self.cw.iiwa_q, self.cw.iiwa_q + NQ), None
            for tk in np.arange(t, self.world.duration, 0.05):
                x = cw.full_state(tk)[0].copy()
                x[x_s] = q
                if not all(c.CheckSatisfied(x) for c in self.min_distance):
                    hit = float(tk)
                    break
            self._hit = (q.copy(), hit)
        return self._hit[1]

    def _dodge(self, t, t_s, q):
        """(info, JointTrajectory or None): hold q until t_s, then keep clear of everything until the end of the
        scene, from rest to rest, with minimum path energy (it moves only as much as it has to)."""
        tic = time.perf_counter()
        D = self.world.duration - t_s
        trajopt, P, Td, w, dw = self._trajopt(int(np.ceil(D / self.hold_knot_spacing)) + 3, self.accel_limit)
        prog = trajopt.get_mutable_prog()
        trajopt.AddPathEnergyCost(1.0)
        trajopt.AddDurationConstraint(D, D)
        trajopt.AddPathPositionConstraint(q, q, 0.0)
        for s in (0.0, 1.0):
            trajopt.AddPathVelocityConstraint(np.zeros(NQ), np.zeros(NQ), s)
        for tk in np.arange(self.dodge_sample_spacing, D + 1e-9, self.dodge_sample_spacing):
            for c in self.min_distance:
                self._add(prog, self._clearance(c), c.lower_bound(), c.upper_bound(), tk / D, P, Td, w, dw, t_s)
        self._guess(prog, P, Td, w, np.array([0.0, 1.0]), np.array([q, q]), D)
        result, info = self._solve(prog, Td, tic)
        info.update(t0=t_s, dodge=True)
        if not info["ok"]:
            return info, None
        traj = trajopt.ReconstructTrajectory(result)
        s = np.append(np.arange(0.0, D, self.period), D)
        ts, qs = np.append(t, t_s + s), np.vstack([q, *(traj.value(x).ravel() for x in s)])
        return info, JointTrajectory(ts, qs, np.full(len(ts), WSG_OPEN))

    # ---- optimisation helpers ------------------------------------------------------
    def _trajopt(self, n_control_points, accel_limit):
        """A cubic B-spline trajectory optimisation within the joint limits, and its basis functions w(s), w'(s)."""
        N = n_control_points
        trajopt = KinematicTrajectoryOptimization(NQ, N, 4)
        margin = 0.05
        trajopt.AddPositionBounds(self.robot.q_lower + margin, self.robot.q_upper - margin)
        vmax = self.v_scale * self.robot.v_limits
        trajopt.AddVelocityBounds(-vmax, vmax)
        trajopt.AddAccelerationBounds(-accel_limit * np.ones(NQ), accel_limit * np.ones(NQ))
        weights = BsplineTrajectory(trajopt.basis(), [np.eye(N)[:, [j]] for j in range(N)])
        dweights = weights.MakeDerivative()
        return (trajopt, trajopt.control_points(), trajopt.duration(),
                lambda s: weights.value(s).ravel(), lambda s: dweights.value(s).ravel())

    @staticmethod
    def _guess(prog, P, T, w, s_k, qs, T_guess):
        """Initial guess: least-squares fit of the control points to the path qs at s_k (interpolated)."""
        s = np.linspace(0.0, 1.0, 40)
        q = np.array([np.interp(s, np.clip(s_k, 0.0, 1.0), qs[:, j]) for j in range(NQ)]).T
        prog.SetInitialGuess(P, np.linalg.lstsq(np.array([w(x) for x in s]), q, rcond=None)[0].T)
        prog.SetInitialGuess(T, T_guess)

    @classmethod
    def _guess_from(cls, prog, P, T, w, traj, D):
        """Initial guess: an earlier solution `traj` (a B-spline on the same basis: exact), re-timed to duration D."""
        s = np.linspace(0.0, 1.0, 40)
        cls._guess(prog, P, T, w, s, np.array([traj.value(x * traj.end_time()).ravel() for x in s]), D)

    def _solve(self, prog, T, tic, reserve=0.0, warm=False):
        """SNOPT at optimality_tol, or at refine_tol if `warm` (from an earlier solution). With refine_inline, then
        again at refine_tol from that solution if that likely fits before the deadline (minus `reserve` s), kept if it
        succeeds with a cost no higher."""
        sid = self.solver.solver_id()
        prog.SetSolverOption(sid, "Major feasibility tolerance", 1e-4)
        prog.SetSolverOption(sid, "Major optimality tolerance", self.refine_tol if warm else self.optimality_tol)
        prog.SetSolverOption(sid, "Verify level", -1)  # no finite-difference check of the (exact) gradients
        t_loose = time.perf_counter()
        result = self.solver.Solve(prog)
        t_loose = time.perf_counter() - t_loose
        refined = warm
        if (not warm and self.refine_inline and result.is_success()
                and self.deadline - reserve - time.time() > 3.0 * t_loose):  # (a refine took ~2x)
            prog.SetInitialGuessForAllVariables(result.GetSolution())
            prog.SetSolverOption(sid, "Major optimality tolerance", self.refine_tol)
            r2 = self.solver.Solve(prog)
            if r2.is_success() and r2.get_optimal_cost() <= result.get_optimal_cost():
                result, refined = r2, True
        info = {"ok": result.is_success(), "solve_ms": 1e3 * (time.perf_counter() - tic),
                "T": float(result.GetSolution(T)), "cost": result.get_optimal_cost(),
                "status": result.get_solver_details().info, "refined": refined}
        self.solve_log.append(info)
        return result, info

    def _grasp_target(self, t, dz=0.0):
        """Grasp pose (position, rotation matrix) at (AutoDiff) time t: the cart moves at constant velocity."""
        X = self.world.grasp_pose(_value(t))
        return X.translation() + self.v_obj * (t - _value(t)) + [0, 0, dz], X.rotation().matrix()

    def _pose_error(self, q, qd, t, dz=0.0):
        X, _ = self._ee(q, qd)
        p, R = self._grasp_target(t, dz)
        return np.concatenate([X.translation() - p, _vee(R.T @ X.rotation().matrix())])

    @staticmethod
    def _add(prog, f, lb, ub, s, P, T, w, dw, t0):
        """Constraint lb <= f(q(s), qdot(s), t0 + s T) <= ub on the control points active at s and T.

        q, qdot and t are linear in the control points (and T); their gradients are built with
        numpy and handed to f as AutoDiff, which is much faster than AutoDiff arithmetic in Python."""
        ws, dws = w(s), dw(s)
        idx = np.flatnonzero((np.abs(ws) > 1e-12) | (np.abs(dws) > 1e-12))
        ws, dws = ws[idx], dws[idx]
        Jq = np.hstack([np.kron(ws, np.eye(NQ)), np.zeros((NQ, 1))])  # dq/d(P, T)
        Jt = np.append(np.zeros(len(idx) * NQ), s)  # dt/d(P, T)

        def g(z):
            if z.dtype != object:
                Pz, Tz = z[:-1].reshape(len(idx), NQ).T, z[-1]
                return f(Pz @ ws, Pz @ dws / Tz, t0 + s * Tz)
            zv, G = ExtractValue(z).ravel(), ExtractGradient(z)
            Pz, Tz = zv[:-1].reshape(len(idx), NQ).T, zv[-1]
            qd = Pz @ dws / Tz
            Jqd = np.hstack([np.kron(dws, np.eye(NQ)) / Tz, -qd[:, None] / Tz])
            return f(
                InitializeAutoDiff(Pz @ ws, Jq @ G).ravel(),
                InitializeAutoDiff(qd, Jqd @ G).ravel(),
                InitializeAutoDiff([t0 + s * Tz], (Jt @ G)[None, :])[0, 0],
            )

        prog.AddConstraint(g, np.asarray(lb, float), np.asarray(ub, float), np.concatenate([P[:, idx].T.ravel(), [T]]))

    def _clearance(self, constraint):
        """Minimum distance at (q, t): the world's joints are where the prediction puts them at t."""
        cw, s = self.cw, slice(self.cw.iiwa_q, self.cw.iiwa_q + NQ)

        def f(q, qd, t):
            x, xdot = cw.full_state(_value(t))
            x = x.copy()
            if q.dtype != object:
                x[s] = q
                return constraint.Eval(x)
            x[s] = ExtractValue(q).ravel()
            dx = np.outer(xdot, ExtractGradient(np.array([t]))[0])  # the world moves with t
            dx[s] = ExtractGradient(q)
            return constraint.Eval(InitializeAutoDiff(x, dx).ravel())

        return f

    def _ee(self, q, qd):
        """Gripper pose and spatial velocity in W (float or AutoDiff, following q)."""
        if q.dtype == object:
            plant, ctx, G = self.plant_ad, self.ctx_ad, self.G_ad
        else:
            plant, ctx, G = self.robot.plant, self.robot.context, self.robot.G
        iiwa = plant.GetModelInstanceByName("iiwa")
        plant.SetPositions(ctx, iiwa, q)
        plant.SetVelocities(ctx, iiwa, qd)
        return plant.CalcRelativeTransform(ctx, plant.world_frame(), G), G.CalcSpatialVelocityInWorld(ctx)


def world_kwargs(world) -> dict | None:
    """How to rebuild `world` in another process: None for the exact model, PredictedWorldModel.to_kwargs() otherwise."""
    return world.to_kwargs() if hasattr(world, "to_kwargs") else None


def _seed_worker(conn, spec, kwargs, world_kw=None):
    """A process that plans one seed per task (HybridController with n_workers > 1): it sends (task, info, plan)
    for each plan as it has it (loose, then refined), then (task, None, None)."""
    from dyngrasp.world import PredictedWorldModel

    c = HybridController(**{**kwargs, "n_workers": 1})
    c.refine_inline = False
    c.reset(PredictedWorldModel(spec, **world_kw) if world_kw else WorldModel(spec), RobotModel(), None)
    conn.send("ready")
    for task, *args in iter(conn.recv, None):
        if hasattr(c.world, "set_now"):
            c.world.set_now(args[0])  # the task's current time t: the prediction is anchored there
        for info, plan in c._try_seed(*args):
            conn.send((task, info, plan))
        conn.send((task, None, None))
