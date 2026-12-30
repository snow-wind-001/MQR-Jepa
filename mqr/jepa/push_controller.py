"""Step-by-step PushCube adapter for the v4 continual stream.

Actions use a terminal option selected on the staging history. If motor
estimation fails, filter public measurements and suspend rule updates.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .continual_stream_v4 import measure_runtime_bytes
from .grow_world_model import MQRJEPAGrowWorldModel
from .push_actuation import ActuatorProbe, LatentActionFit, ProbeMode, aligned_action
from .push_dynamics import ContactServo, SourcePush, _normal
from .push_value import PushValueAgent, ValueConfig


class _PushObserver:
    """Complementary filter for the planar pose and velocity channels of a 27-D observation.

    The first control uses a nominal source start. Fuse contact and redundant
    relative measurements only after the commanded transition has completed.
    """

    def __init__(self, start: np.ndarray, neutral: np.ndarray) -> None:
        self.estimate = start.copy()
        self.neutral = neutral[:2].copy()

    def update(self, servo: ContactServo, action: np.ndarray, measured: np.ndarray, hit: bool) -> None:
        x = self.estimate.copy()
        v, u = 2 * x[2:4], 2 * x[7:9]
        free = servo.flow.predict(v.astype(np.float64), action)
        if hit:
            n, _ = _normal(x)
            response = servo.response[0]
            impulse = max(0., float((free - u) @ n)) / (1. + response)
            v_next = free - n * impulse
            u_next = .75 * u + response * n * impulse
        else:
            v_next, u_next = free, .5 * u
        pusher = x[:2] + servo.dt * (.4 * v + .6 * v_next)
        cube = x[4:6] + servo.dt * (.4 * u + .6 * u_next)
        # Channels 19:23 store cube minus pusher and neutral goal minus cube.
        cube_meas = .5 * (measured[4:6] + self.neutral - measured[21:23])
        pusher_meas = .5 * (measured[:2] + cube - measured[19:21])
        v_next += .4 * (2 * measured[2:4] - v_next)
        u_next += .4 * (.65 if hit else .18) * (2 * measured[7:9] - u_next)
        pusher += .2 * (pusher_meas - pusher)
        cube += .2 * (1. if hit else .4) * (cube_meas - cube)
        # Softly trust the cube more than the pusher in the contact constraint.
        delta = cube - pusher
        radius = max(float(np.linalg.norm(delta)), 1e-4)
        error = radius - servo.geometry.stand_off
        if hit or error < 0.:
            pusher += .65 * delta / radius * error
            cube -= .35 * delta / radius * error
        x[:2], x[2:4], x[4:6], x[7:9] = pusher, .5 * v_next, cube, .5 * u_next
        self.estimate = x


class OutcomePushController:
    """Implement ContinualStreamAgent without querying a target expert.

    The base readout is slot 0. Only applied history readouts count as
    nonzero slots. Nominal geometry control can change the original actions.
    Optional alignment and one-step actuator tests require reliable staging
    motion. Probe steps count toward the same control horizon as every push.
    Keep velocity verification enabled except for simulation ablations.
    """

    def __init__(self, backbone: MQRJEPAGrowWorldModel, demonstrations: Sequence[SourcePush],
                 cfg: ValueConfig = ValueConfig(), *, filter_unreliable: bool = True,
                 align: bool = False, actuator: ProbeMode = "none", check_velocity: bool = True) -> None:
        self.align = align
        self.actuator = actuator
        self.check_velocity = check_velocity
        self.agent = PushValueAgent(backbone, demonstrations, cfg)
        self.calibration = (LatentActionFit.fit(self.agent.model, demonstrations, actuator)
                            if actuator in ("effect", "inverse") else None)
        self._probe = ActuatorProbe(actuator, 1, self.calibration, self.check_velocity)
        self.filter_unreliable = filter_unreliable
        self._start = np.median(np.stack([d.observations[0] for d in demonstrations]), axis=0)
        self._base_bytes = backbone.resident_bytes()
        self._base_parameters = backbone.parameter_count()
        self._observer: _PushObserver | None = None
        self._servo: ContactServo | None = None
        self._step = 0
        self._awaiting = False
        self._active = [0]
        self._operation = "initial"
        self._grew = False
        self._runtime = self._payload()

    def _payload(self) -> int:
        a = self.agent
        candidate = a.pending.ring if a.pending is not None else None
        arrays = [a.geometry, a.direction, a.body_reference, a.events, a.contexts, a.endpoint_codes,
                  self._start, self._observer, self._servo, self._probe, self.calibration, a.current,
                  getattr(a, "readout", None), getattr(a, "coverage", None), a.detector]
        if candidate is not None and candidate not in a.model.rings:
            arrays.append(candidate)
        return a.model.resident_bytes() + measure_runtime_bytes(arrays) + sum(len(key) for key in a._seen)

    def reset_episode(self, goal_obs: np.ndarray, *, pre_obs_seq: np.ndarray | None = None,
                      pre_act_seq: np.ndarray | None = None) -> None:
        """Use only neutral goal [27], public states [T+1,27] and staging actions [T,2]."""
        if pre_obs_seq is None or pre_act_seq is None:
            raise ValueError("Staging history is required for the two-option policy")
        a = self.agent
        h = a.encode(pre_obs_seq, pre_act_seq, goal_obs)
        d = a.decide(h)
        self._active = [0, d.ring_id] if d.ring_id else [0]
        self._servo = a.servo(d)
        self._probe = ActuatorProbe(self.actuator if h.flow.reliable else "none", d.side,
                                    self.calibration, self.check_velocity)
        self._observer = (_PushObserver(self._start, h.neutral)
                          if self.filter_unreliable and not h.flow.reliable else None)
        self._operation = "filtered" if self._observer is not None else ("event" if d.used else "source")
        self._runtime = self._payload()
        self._grew = False
        self._step = 0
        self._awaiting = False

    def act(self, obs: np.ndarray, step_idx: int, prev_action: np.ndarray) -> np.ndarray:
        """Make exactly one action prediction before each observed transition."""
        if self._servo is None or self._awaiting or step_idx != self._step:
            raise RuntimeError("Reset the episode and observe each action once in order")
        if not self._probe.sign:
            action = self._probe.start(self.agent.model, self._servo.flow, obs)
        elif self.align and self._servo.flow.reliable:
            action = self._probe.sign * aligned_action(self._servo, obs)
        else:
            state = obs if self._observer is None else self._observer.estimate
            action = self._probe.sign * self._servo.action(state)
        self._awaiting = True
        return action

    def observe_transition(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray,
                           info: dict[str, Any] | None = None) -> dict:
        """Consume only physical contact and wall telemetry after the step."""
        if self._servo is None or not self._awaiting:
            raise RuntimeError("No outstanding control action")
        if info is None or "pusher_cube_contact" not in info or "contact_violation" not in info:
            raise ValueError("Contact and wall observations are required")
        contact = bool(info["pusher_cube_contact"])
        if not self._probe.sign:
            self._probe.resolve(self.agent.model, next_obs)
        action = self._probe.sign * action
        if self._observer is not None:
            obs = self._observer.estimate
            self._observer.update(self._servo, action, next_obs, contact)
            next_obs = self._observer.estimate
        self._servo.observe(obs, action, next_obs, contact=contact, wall=info["contact_violation"])
        self._step += 1
        self._awaiting = False
        return {}

    def observe_episode_end(self, obs_traj: np.ndarray, act_traj: np.ndarray, next_obs_traj: np.ndarray,
                            *, success: bool, **unused: Any) -> dict:
        """Only the binary environment outcome is passed to the online rule learner."""
        del obs_traj, act_traj, next_obs_traj, unused
        a = self.agent
        if self._awaiting or not self._step or a.current is None or self._servo is None:
            raise RuntimeError("Complete all physical transitions before feedback")
        before = a.model.n_rings
        a.finish(a.current, self._servo, success=success)
        self._grew = a.model.n_rings > before
        self._observer = None
        self._servo = None
        self._runtime = self._payload()
        return self.get_state_summary()

    def get_state_summary(self) -> dict:
        """Expose executed options and committed capacity to the v4 evaluator."""
        a = self.agent
        model = a.model
        return dict(active_slot_idx=self._active[-1], active_slots=len(self._active),
                    active_rings=len(self._active), active_ring_ids=list(self._active), total_rings=model.n_rings,
                    active_readouts=sum(ctx.rule is not None for ctx in a.contexts), active_gauges=0,
                    base_bytes=self._base_bytes, total_runtime_bytes=self._runtime,
                    added_params=model.parameter_count() - self._base_parameters,
                    calibration_parameters=self.calibration.weights.numel() if self.calibration else 0,
                    proposed_sign=self._probe.proposed, velocity_errors=self._probe.velocity_errors,
                    actuator_sign=self._probe.sign, probe_mode=self._probe.mode, probe_errors=self._probe.errors,
                    last_operation=self._operation, grew_this_episode=self._grew,
                    noise_rejected_this_episode=a.context < 0)

