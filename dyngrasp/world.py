"""WorldModel: the shared "predicted state" object.

The core comparison uses ground-truth poses, so prediction is exact: the world
model evaluates the scenario's scripted paths at any time, past or future.  The
controllers ask it where the target and the obstacles *will be*; the harness
measures where they actually are.

Everything is expressed in the world frame W.  See objects.py for the frames
U (upright object) and G (gripper).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform, RotationMatrix

from dyngrasp.objects import ObjectInfo, get_object
from dyngrasp.paths import Path
from dyngrasp.scenario import ObstacleSpec, ScenarioSpec
from dyngrasp.scene import Scene


@dataclass
class ObstacleState:
    name: str
    shape: str  # "sphere" | "box"
    dims: np.ndarray  # sphere: [r]; box: full extents (axis-aligned, never rotates)
    p: np.ndarray  # centre position
    v: np.ndarray  # centre velocity
    radius: float  # bounding-sphere radius (conservative for boxes)


@dataclass
class WorldState:
    """Snapshot of the (predicted) world at time t."""

    t: float
    X_WU: RigidTransform  # upright-object frame
    v_target: np.ndarray  # translational velocity of the target (= cart)
    X_WG_grasp: RigidTransform  # nominal top-down grasp pose for the target
    obstacles: list[ObstacleState]
    target_reachable: bool


class WorldModel:
    def __init__(self, spec: ScenarioSpec):
        self.spec = spec
        self.object: ObjectInfo = get_object(spec.target.object)
        self.cart_path: Path = spec.cart.path
        self._obstacles: list[tuple[ObstacleSpec, Path]] = [(o, o.get_path()) for o in spec.obstacles]

    # ---- timing -------------------------------------------------------------
    @property
    def t_enter(self) -> float:
        """When the target comes within reach (|y| < REACH_Y)."""
        return self.spec.cart.t_enter

    @property
    def t_exit(self) -> float:
        return self.spec.cart.t_exit

    @property
    def t_closest(self) -> float:
        """When the cart passes y = 0, closest to the robot base."""
        return self.spec.cart.t_closest

    @property
    def duration(self) -> float:
        return self.spec.duration

    def target_reachable(self, t: float) -> bool:
        return self.t_enter <= t <= self.t_exit

    # ---- target -------------------------------------------------------------
    def cart_pose(self, t: float) -> RigidTransform:
        """Frame C: centre of the cart's top surface."""
        return RigidTransform(self.cart_path.position(t))

    def target_pose(self, t: float) -> RigidTransform:
        """X_WU(t): upright-object frame (footprint centre on the cart surface, z up)."""
        return RigidTransform(RotationMatrix.MakeZRotation(self.spec.target.yaw), self.cart_path.position(t))

    def target_body_pose(self, t: float) -> RigidTransform:
        """X_WO(t): the object's own body frame, as the plant reports it."""
        return self.target_pose(t) @ self.object.X_UO

    def target_centre(self, t: float) -> np.ndarray:
        return self.target_pose(t) @ self.object.p_UO_centre

    def target_velocity(self, t: float) -> np.ndarray:
        return self.cart_path.velocity(t)

    def grasp_pose(self, t: float, X_UG: RigidTransform | None = None) -> RigidTransform:
        """Gripper pose that grasps the target at time t (default: nominal top-down)."""
        return self.target_pose(t) @ (X_UG if X_UG is not None else self.object.X_UG_grasp)

    # ---- obstacles ------------------------------------------------------------
    @property
    def obstacle_specs(self) -> list[ObstacleSpec]:
        return [o for o, _ in self._obstacles]

    @property
    def obstacle_paths(self) -> list[Path]:
        """The (predicted) path of every obstacle, in obstacle_specs order. Consumers that pose bodies themselves
        (CollisionWorld.full_state, SpaceTimeChecker) must use these and `cart_path`, never the spec's paths, so
        that a PredictedWorldModel's error reaches every query."""
        return [p for _, p in self._obstacles]

    def obstacle_states(self, t: float) -> list[ObstacleState]:
        return [
            ObstacleState(
                name=o.name,
                shape=o.shape,
                dims=np.asarray(o.dims, float),
                p=path.position(t),
                v=path.velocity(t),
                radius=o.bounding_radius,
            )
            for o, path in self._obstacles
        ]

    def obstacle_positions(self, t: float) -> np.ndarray:
        """(N, 3) obstacle centres at time t."""
        return np.array([path.position(t) for _, path in self._obstacles]).reshape(-1, 3)

    def swept_capsules(self, t0: float, t1: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """(p(t0), p(t1), radius) per obstacle: the swept volume over [t0, t1] as a capsule.

        For a linear path this is exact up to the bounding sphere; for a parabolic
        path it is the chord, which is adequate for short horizons.
        """
        return [(path.position(t0), path.position(t1), o.bounding_radius) for o, path in self._obstacles]

    # ---- snapshot ---------------------------------------------------------------
    def snapshot(self, t: float) -> WorldState:
        return WorldState(
            t=t,
            X_WU=self.target_pose(t),
            v_target=self.target_velocity(t),
            X_WG_grasp=self.grasp_pose(t),
            obstacles=self.obstacle_states(t),
            target_reachable=self.target_reachable(t),
        )

    # ---- kinematic plant support ------------------------------------------------
    def set_kinematic_state(self, kin: Scene, root_context, t: float, q: np.ndarray | None = None) -> None:
        """Pose a kinematic diagram (scene.build_kinematic_diagram) at time t.

        Sets the cart, the obstacles and the target to their scripted poses and,
        if given, the iiwa to q.  Collision / distance queries on its SceneGraph
        then answer "would configuration q collide at time t".
        """
        ctx = kin.plant.GetMyMutableContextFromRoot(root_context)
        p = kin.plant
        p.SetPositions(ctx, kin.cart, self.cart_path.position(t)[:2])
        p.SetVelocities(ctx, kin.cart, self.cart_path.velocity(t)[:2])
        for o, path in self._obstacles:
            p.SetPositions(ctx, kin.obstacles[o.name], path.position(t))
            p.SetVelocities(ctx, kin.obstacles[o.name], path.velocity(t))
        kin.plant.SetFreeBodyPose(ctx, kin.target_body, self.target_body_pose(t))
        if q is not None:
            kin.plant.SetPositions(ctx, kin.iiwa, np.asarray(q, float))


# ---- imperfect prediction ---------------------------------------------------------------------
class WarpedPath(Path):
    """`base` traversed `factor` times faster from the model's current time: the present is exact, the error grows
    with the horizon. position(t) = base(now + factor (t - now)), velocity = factor * base'(.)."""

    def __init__(self, base: Path, factor: float, model: "PredictedWorldModel"):
        self.base, self.factor, self.model = base, float(factor), model

    def _tau(self, t: float) -> float:
        now = self.model.now
        return now + self.factor * (t - now)

    def position(self, t):
        return self.base.position(self._tau(t))

    def velocity(self, t):
        return self.factor * self.base.velocity(self._tau(t))

    @property
    def t_start(self):
        return self.base.t_start

    @property
    def t_end(self):
        return self.base.t_end

    def to_dict(self):
        return {"warped": self.base.to_dict(), "factor": self.factor}


class PredictedWorldModel(WorldModel):
    """A world model whose forecast is imperfect: every moving body (the cart and each obstacle) is predicted to
    move along its true path at a speed off by a factor (1 + delta), delta ~ N(0, eps) drawn once per scene (and
    `seed`), clipped to [0.2, 1.8]. The prediction is anchored at the present: `set_now(t)` (called by the harness
    before every controller call) makes the predicted pose at t exact, so the error at horizon h is about
    delta * v * h, as for a velocity estimate that is biased. The times the target enters and leaves reach move
    accordingly. The simulation runs the true scene; only the controllers' view changes."""

    def __init__(self, spec: ScenarioSpec, eps: float = 0.0, seed: int = 0, factors: dict[str, float] | None = None):
        super().__init__(spec)
        self.eps, self.seed, self.now = float(eps), int(seed), 0.0
        if factors is None:
            rng = np.random.default_rng([int(seed), zlib.crc32(spec.name.encode()), 0x9E37])
            names = ["cart"] + [o.name for o in spec.obstacles]
            factors = {n: float(np.clip(1.0 + rng.normal(0.0, self.eps), 0.2, 1.8)) for n in names}
        self.factors = dict(factors)
        self.cart_path = WarpedPath(spec.cart.path, self.factors["cart"], self)
        self._obstacles = [(o, WarpedPath(path, self.factors[o.name], self)) for o, path in self._obstacles]

    def to_kwargs(self) -> dict:
        """Arguments that rebuild this model (for a planner's worker processes); call set_now there too."""
        return {"eps": self.eps, "seed": self.seed, "factors": self.factors}

    def set_now(self, t: float) -> None:
        self.now = float(t)

    def _predicted_time(self, t_true: float) -> float:
        """When the cart is predicted to reach the point it truly reaches at t_true."""
        return self.now + (t_true - self.now) / self.factors["cart"]

    @property
    def t_enter(self) -> float:
        return self._predicted_time(self.spec.cart.t_enter)

    @property
    def t_exit(self) -> float:
        return self._predicted_time(self.spec.cart.t_exit)

    @property
    def t_closest(self) -> float:
        return self._predicted_time(self.spec.cart.t_closest)
