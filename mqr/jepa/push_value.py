"""Outcome-conditioned option control for a frozen MQR-JEPA PushCube backbone.

This experimental policy uses two terminal regions estimated from source pushes.
It receives observable state, executed actions, contact telemetry and binary
success. It never receives the hidden goal, its distance or a target expert.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal, Sequence

import numpy as np
import torch

from .grow_world_model import GrowableOrthogonalRing, MQRJEPAGrowWorldModel
from .push_dynamics import ContactServo, FreeMotion, PushGeometry, SourcePush, check_motion
from .push_history import (
    DirectionReadout, EventTrainingSet, PrefixTrace, event_readout, prefix_trace, summed_readout,
)


@dataclass(frozen=True)
class ValueConfig:
    """Opt-in settings. All methods share source data and a two-option control space."""

    feature: Literal["jepa", "probe", "actor", "memory", "memory_poly", "current"] = "probe"
    growth: Literal["none", "readout", "sum", "ring"] = "ring"
    control: Literal["fixed", "free", "full"] = "full"
    reward_updates: bool = True
    neutral_body: bool = True
    jitter_events: bool = False
    use_innovation: bool = True
    motor_context: bool = True
    reward_routing: bool = True
    max_contexts: int = 6
    min_support: int = 3
    future_episodes: int = 2
    min_brier_gain: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        if not 2 <= self.min_support <= 8 or self.future_episodes < 2 or self.max_contexts < 1:
            raise ValueError("Need support, independent future checks and at least one context")
        if self.growth not in ("none", "readout", "sum", "ring") or self.control not in ("fixed", "free", "full"):
            raise ValueError("Unknown capacity or contact configuration")
        if self.feature not in ("jepa", "actor", "probe", "memory", "memory_poly", "current"):
            raise ValueError("Unknown source direction feature")
        if not 0 < self.min_brier_gain <= 1:
            raise ValueError("min_brier_gain must be in (0,1]")


@dataclass(frozen=True)
class History:
    """Only the causal observations available before action selection."""

    prefix: np.ndarray
    actions: np.ndarray
    neutral: np.ndarray
    trace: PrefixTrace
    key: bytes
    flow: FreeMotion
    source_score: float

    @property
    def query(self) -> float:
        return float(np.sign(self.prefix[-1, -1]))

    @property
    def direction(self) -> int:
        return 1 if self.source_score >= 0 else -1

    @property
    def evidence(self) -> float:
        """A small source readout margin is weak evidence of a rule reversal."""
        return float(np.clip(2. * self.source_score, -1., 1.))


@dataclass
class PolarityValue:
    """Bounded log odds of the original vs reversed readout of a binary option.

    log odds are in units of a single reliable outcome. Failures without an
    achieved push do not identify the rule and contribute no negative label.
    """

    log_odds: float = 1.25

    def score(self, feature: float) -> float:
        return float(np.clip(feature, -1., 1.) * np.tanh(self.log_odds * 1.3))

    def update(self, feature: float, selected: int, success: bool, delivered: bool, close: bool) -> None:
        if not (success or delivered):
            return
        evidence = float(np.clip(feature, -1., 1.)) * selected * (1 if success else -1)
        strength = 1.25 if not success and close else 1.0
        self.log_odds = float(np.clip(0.85 * self.log_odds + strength * evidence, -1.25, 1.25))


@dataclass(frozen=True)
class Sample:
    history: History
    selected: int
    success: bool

    @property
    def preferred(self) -> int:
        return self.selected if self.success else -self.selected


@dataclass(frozen=True)
class Rule:
    """A sparse history-conditioned value direction fitted on support only."""

    index: int
    query_interaction: bool
    sign: int

    def feature(self, events: np.ndarray, query: float) -> float:
        return float(events[self.index] * self.sign * (query if self.query_interaction else 1.))


@dataclass
class RulePosterior:
    """Filter four explanations of a delivered push within one motor context.

    Hypotheses are the source direction, its reverse, the verified event rule
    and its reverse. A small switch prior keeps old hypotheses recoverable.
    """

    weights: np.ndarray = field(default_factory=lambda: np.array([0., 0., 1., 0.]))
    source_mass: float = .5

    @property
    def uses_event(self) -> bool:
        return bool(self.weights[2:].max() > self.weights[:2].max())

    def score(self, feature: float) -> float:
        plus, minus = self.weights[2:]
        return PolarityValue().score(feature) * float((plus - minus) / max(plus + minus, 1e-12))

    def update(self, source: float, event: float, preferred: int) -> None:
        source_mass = self.source_mass
        switch = np.array([.8 * source_mass, .2 * source_mass, (1 - source_mass) / 2, (1 - source_mass) / 2])
        prior = .84 * self.weights + .16 * switch
        predictions = np.array([source, -source, event, -event])
        likelihood = (1. + .96 * preferred * predictions) * .5
        self.weights = prior * likelihood
        self.weights /= self.weights.sum()


@dataclass
class Context:
    # Indexing by a measured motor response is a prior, not evidence of a goal.
    signature: np.ndarray
    parent: PolarityValue = field(default_factory=PolarityValue)
    recent: deque[Sample] = field(default_factory=lambda: deque(maxlen=8))
    rule: Rule | None = None
    value: PolarityValue = field(default_factory=PolarityValue)
    posterior: RulePosterior | None = None
    excess_error: float = 0.
    admission: dict | None = None

    def score(self, feature: float) -> float:
        return self.value.score(feature) if self.posterior is None else self.posterior.score(feature)


@dataclass
class Candidate:
    context: int
    rule: Rule
    ring: GrowableOrthogonalRing | None
    used: set[bytes]
    log: dict


@dataclass(frozen=True)
class Decision:
    """Pre-feedback scores. Positive score prefers the positive lateral outcome."""

    history: History
    context: int
    parent_score: float
    score: float
    rule_feature: float
    ring_id: int
    shadow: float | None
    ring_version: str | None
    used: bool
    checked: bool

    @property
    def side(self) -> int:
        return 1 if self.score >= 0 else -1

    @property
    def parent_side(self) -> int:
        return 1 if self.parent_score >= 0 else -1

    @staticmethod
    def probability(score: float, side: int) -> float:
        """Estimated P(success | history, side, physical delivery)."""
        return 0.5 * (1. + side * score)


class PushValueAgent:
    """History-conditioned outcome learner with zero initial extra slots.

    A candidate's projection into the frozen shared memory remains zero. Its
    only path to action is through its terminal-value readout. We therefore
    report goal prediction and JEPA transition prediction separately.
    """

    @torch.no_grad()
    def __init__(self, backbone: MQRJEPAGrowWorldModel, source: Sequence[SourcePush],
                 cfg: ValueConfig = ValueConfig()) -> None:
        if backbone.n_rings != 1 or not backbone.cfg.use_ring or backbone.cfg.obs_dim != 27:
            raise ValueError("Expected a single-ring 27-D state backbone")
        self.cfg = cfg
        self.model = backbone.clone_model().cpu().eval().requires_grad_(False)
        self._history_model = self.model
        self.committed_reads = 0
        self.geometry = PushGeometry.calibrate(source)
        obs = np.stack([demo.prefix for demo in source])
        self.body_reference = obs[:, :, :23].mean(axis=(0, 1))
        if cfg.neutral_body:
            obs[:, :, :23] = self.body_reference
        act = np.stack([demo.staging_actions for demo in source])
        goals = np.stack([demo.goal_obs for demo in source])
        trace = prefix_trace(self.model, torch.as_tensor(obs), torch.as_tensor(act), torch.as_tensor(goals))
        self.direction = DirectionReadout.fit(trace, source, cfg.feature)
        self.contexts = [Context(self.geometry.nominal.signature)]
        self.context = 0
        self.trials: list[dict] = []
        self.pending: Candidate | None = None
        self.current: Decision | None = None
        self.events: EventTrainingSet | None = None
        self.ring_id: int | None = None
        self.detector: GrowableOrthogonalRing | None = None
        self.interactions = 0
        self._seen: deque[bytes] = deque(maxlen=512)
        # Frozen latent endpoints are used for scorer-only goal prediction errors.
        last = torch.as_tensor(np.stack([d.observations[-1] for d in source]))
        target = self.model.encode(last, update_bn=False)[1].cpu().numpy()
        signs = np.sign(last[:, 5].numpy() - goals[:, 1])
        self.endpoint_codes = np.stack([target[signs == s].mean(0) for s in (-1, 1)])
        if cfg.growth != "none" and cfg.reward_updates:
            data = EventTrainingSet.create(obs, trace)
            labels = data.signs(len(source))
            if cfg.growth == "readout":
                features = self._readout_features(trace)
                self.readout = np.linalg.solve(features.T @ features + np.eye(features.shape[1]) * .1,
                                               features.T @ labels)
            else:
                self.events = data.jitter_pusher(self.model, obs, act, goals, cfg.seed) if cfg.jitter_events else data
            # Prefer a cue not already used for the nominal outcome in either query group.
            query = np.sign(obs[:, -1, -1])
            association = labels * signs[:, None]
            self.coverage = np.maximum(abs(association.mean(0)), abs((association * query[:, None]).mean(0)))

    @staticmethod
    def _readout_features(trace: PrefixTrace) -> np.ndarray:
        return np.column_stack((trace.features("memory"), trace.features("jepa"), np.ones(len(trace.z))))

    @torch.no_grad()
    def encode(self, obs: np.ndarray, actions: np.ndarray, neutral: np.ndarray) -> History:
        """Encode one staging history. No navigation or outcome data allowed."""
        check_motion(obs, actions)
        prefix = np.asarray(obs, dtype=np.float32).copy()
        commands = np.asarray(actions, dtype=np.float32).copy()
        goal = np.asarray(neutral, dtype=np.float32).copy()
        # Isolate the history query from physical variation. Motor identification
        # and the feedback controller always receive the untouched measurements.
        view = prefix.copy()
        if self.cfg.neutral_body:
            view[:, :23] = self.body_reference
        trace = prefix_trace(self._history_model, torch.from_numpy(view[None]), torch.from_numpy(commands[None]),
                             torch.from_numpy(goal[None]))
        flow = FreeMotion.identify(prefix, commands, self.geometry.nominal)
        key = sha256(prefix.tobytes() + commands.tobytes()).digest()
        return History(prefix, commands, goal, trace, key, flow, float(self.direction.score(trace)[0]))

    def _context_for(self, history: History) -> int:
        if not history.flow.reliable:
            return -1
        if not self.cfg.motor_context:
            return 0
        signature = history.flow.signature
        # Compare motions in command units: log-gain change at a moderate
        # command and the norm of the fitted bias, agnostic to axis reflection.
        distance = np.array([np.linalg.norm((ctx.signature - signature) * [0.2, 1.])
                             for ctx in self.contexts])
        if distance.min() <= .10:
            return int(distance.argmin())
        if len(self.contexts) >= self.cfg.max_contexts:
            return -1
        self.contexts.append(Context(signature.copy()))
        return len(self.contexts) - 1

    def _cancel(self, reason: str) -> None:
        if self.pending is not None:
            self.pending.log.update(status=reason)
            self.pending = None

    def _events(self, history: History, ring: GrowableOrthogonalRing | None) -> np.ndarray:
        if self.cfg.growth == "readout":
            return (self._readout_features(history.trace) @ self.readout)[0].clip(-1, 1)
        if ring is None:
            raise RuntimeError("Missing outcome ring")
        if self.cfg.growth == "sum":
            return summed_readout(ring, history.trace)[0]
        if self.ring_id is not None and ring is self.model.rings[self.ring_id]:
            self.committed_reads += 1
        return event_readout(ring, history.trace)[0]

    @staticmethod
    def _version(ring: GrowableOrthogonalRing) -> str:
        digest = sha256()
        for v in ring.state_dict().values():
            digest.update(v.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def decide(self, history: History) -> Decision:
        """Choose one option before acting, recording any shadow prediction before feedback."""
        if self.current is not None:
            raise RuntimeError("Finish the preceding action before making a new decision")
        idx = self._context_for(history)
        if idx != self.context:
            self._cancel("context_changed")
            self.context = idx
            if idx >= 0:
                # A new physical regime gives a fresh prior over the source rule.
                # A committed history predictor retains its learned sign on a revisit.
                self.contexts[idx].parent = PolarityValue()
                self.contexts[idx].recent.clear()
        parent = score = float(history.direction * 1e-6)
        used = checked = False
        feature, ring_id, shadow, version = 0., 0, None, None
        if idx >= 0:
            context = self.contexts[idx]
            parent = score = context.parent.score(history.evidence)
            if context.rule is not None:
                checked = True
                ring = self.model.rings[self.ring_id] if self.ring_id is not None else self.detector
                feature = context.rule.feature(self._events(history, ring), history.query)
                routed = context.posterior is None or context.posterior.uses_event
                if routed and abs(feature) >= .25:
                    used = True
                    score = context.score(feature)
                    if self.ring_id is not None:
                        ring_id = int(self.ring_id)
                        version = self._version(ring)
            if self.pending is not None:
                pending = self.pending
                feature_test = pending.rule.feature(self._events(history, pending.ring), history.query)
                shadow = PolarityValue().score(feature_test) if abs(feature_test) >= .25 else parent
        if self.ring_id is not None:
            self.model.set_ring_active(self.ring_id, ring_id == self.ring_id)
        self.current = Decision(history, idx, parent, score, feature, ring_id, shadow, version, used, checked)
        return self.current

    def servo(self, decision: Decision, *, disable_readout: bool = False) -> ContactServo:
        """Build independent execution state for the factual or matched counterfactual branch."""
        side = decision.parent_side if disable_readout else decision.side
        aim = self.geometry.aim(decision.history.neutral, side)
        flow = self.geometry.nominal if self.cfg.control == "fixed" else decision.history.flow
        return ContactServo(self.geometry, flow, aim, compensate=self.cfg.control == "full")

    def replay_score(self, decision: Decision, *, enabled: bool) -> float:
        """Recompute the value with the same weights before accepting any outcome."""
        if decision is not self.current or not decision.ring_id or decision.ring_id != self.ring_id:
            raise ValueError("Expected a live decision with a committed ring")
        ctx = self.contexts[decision.context]
        if not enabled:
            return ctx.parent.score(decision.history.evidence)
        ring = self.model.rings[decision.ring_id]
        if ctx.rule is None or self._version(ring) != decision.ring_version:
            raise RuntimeError("The ring or association changed during execution")
        events = event_readout(ring, decision.history.trace)[0]  # Scoring must not mutate read counts.
        return ctx.score(ctx.rule.feature(events, decision.history.query))

    @torch.no_grad()
    def _propose(self, ctx: Context) -> None:
        if (self.cfg.growth == "none" or ctx.rule is not None or self.pending is not None
                or len(ctx.recent) < self.cfg.min_support):
            return
        samples = list(ctx.recent)
        desired = np.array([s.preferred for s in samples])
        frozen = np.array([s.history.direction for s in samples])
        best_polarity = abs(np.mean(desired * frozen))
        if best_polarity > .5:
            return  # At least one quarter must disagree with either existing polarity.
        query = np.array([s.history.query for s in samples])
        if len(np.unique(query)) < 2:
            return  # Cannot distinguish a query interaction from a single sign.
        ring = None
        if self.cfg.growth in ("ring", "sum"):
            if self.ring_id is not None:
                ring = self.model.rings[self.ring_id]
            elif self.detector is not None:
                ring = self.detector
            else:
                data = self.events
                assert data is not None
                for s in samples:
                    data = data.include(s.history.prefix, s.history.trace)
                ring = data.fit_ring(self.model, self.cfg.seed, use_innovation=self.cfg.use_innovation)
        events = np.stack([self._events(s.history, ring) for s in samples])
        basis = np.stack([events, events * query[:, None]], axis=1)
        correlations = np.mean(desired[:, None, None] * np.sign(basis), axis=0)
        merit = np.abs(correlations) - .10 * self.coverage[None]
        cross, key = np.unravel_index(merit.argmax(), merit.shape)
        score = correlations[cross, key]
        if abs(score) <= max(best_polarity, .5):
            return
        rule = Rule(int(key), bool(cross), 1 if score >= 0. else -1)
        log = dict(proposed_after=self.interactions, context=self.context, support=len(samples),
                   support_score=float(abs(score)), parent_fit=float(best_polarity), key=int(key),
                   interaction=bool(cross), sign=rule.sign, future=[], status="pending",
                   candidate_version=self._version(ring) if ring is not None else None)
        self.trials.append(log)
        self.pending = Candidate(self.context, rule, ring, {s.history.key for s in samples}, log)

    @torch.no_grad()
    def _confirm(self, decision: Decision, success: bool, informative: bool) -> bool:
        trial = self.pending
        if trial is None:
            return False
        if decision.history.key in trial.used:
            self._cancel("duplicate")
            return False
        if not informative or decision.shadow is None or decision.context != trial.context:
            self._cancel("unreliable")
            return False
        trial.used.add(decision.history.key)
        before = decision.probability(decision.parent_score, decision.side)
        after = decision.probability(decision.shadow, decision.side)
        trial.log["future"].append(dict(episode=self.interactions, success=success, side=decision.side,
                                       before=before, after=after, gain=(before-success)**2 - (after-success)**2,
                                       changes_option=bool(decision.side * decision.shadow < 0)))
        rows = trial.log["future"]
        if len(rows) < self.cfg.future_episodes:
            return False
        if (len(rows) < self.cfg.future_episodes + 3 and all(r["success"] for r in rows)
                and all(r["after"] > .5 for r in rows)):
            # The policies have only agreed so far. Keep the same frozen candidate.
            return False
        if (np.mean([r["gain"] for r in rows]) < self.cfg.min_brier_gain
                or not any(r["changes_option"] for r in rows)
                or any(r["after"] == .5 or (r["after"] > .5) != r["success"] for r in rows)):
            self._cancel("rejected")
            return False
        if self.cfg.growth == "sum":
            self.detector = trial.ring
        if self.cfg.growth == "ring" and self.ring_id is None:
            assert trial.ring is not None
            # forward_sequence normally steps even masked rings. Preserve a
            # one-ring module graph sharing all frozen tensor storage so a
            # sleeping event ring genuinely does no work on the causal path.
            tensors = [*self.model.parameters(), *self.model.buffers()]
            self._history_model = copy.deepcopy(self.model, {id(t): t for t in tensors})
            idx = self.model.grow_ring(ring_dim=trial.ring.state_dim, name="outcome_events",
                                       init_b_scale=0., seed=self.cfg.seed)
            self.model.rings[idx].load_state_dict(trial.ring.state_dict())
            self.model.eval().requires_grad_(False)
            self.model.sleep_ring(idx)
            self.ring_id = idx
            if self._version(self.model.rings[idx]) != trial.log["candidate_version"]:
                raise RuntimeError("Candidate changed on admission")
            trial.log["new_ring"] = idx
        ctx = self.contexts[trial.context]
        ctx.rule = trial.rule
        ctx.value = PolarityValue()
        # The source is more plausible near the motion distribution of its demonstrations.
        # The likelihood of each hypothesis still depends on actual delivered outcomes.
        distance = np.linalg.norm((ctx.signature - self.geometry.nominal.signature) * [.2, 1.])
        source_mass = .1 + .4 * np.exp(-.5 * (distance / .10)**2)
        ctx.posterior = RulePosterior(source_mass=float(source_mass)) if self.cfg.reward_routing else None
        ctx.excess_error = 0.
        ctx.admission = trial.log
        ctx.recent.clear()
        trial.log.update(status="accepted", confirmed_after=self.interactions)
        self.events = None  # The frozen detector is shared by later associations.
        self.pending = None
        return True

    def finish(self, decision: Decision, servo: ContactServo, *, success: bool) -> None:
        """One binary update after execution. Shadow rollouts never enter this method."""
        if decision is not self.current:
            raise RuntimeError("Only the current pre-feedback decision can be updated")
        self.current = None
        self.interactions += 1
        history = decision.history
        if not self.cfg.reward_updates or decision.context < 0:
            return
        if history.key in self._seen:
            self._cancel("duplicate")
            return
        self._seen.append(history.key)
        success = bool(success and not servo.wall)
        delivered = servo.delivered
        informative = success or delivered
        ctx = self.contexts[decision.context]
        close = servo.closest < self.geometry.delivery_radius * .5
        if self._confirm(decision, success, informative):
            return
        ctx.parent.update(history.evidence, decision.side, success, delivered, close)
        if ctx.rule is not None:
            if informative and ctx.posterior is not None:
                preferred = decision.side if success else -decision.side
                ctx.posterior.update(history.evidence, decision.rule_feature, preferred)
            if informative and decision.used:
                # Post-admission sequential comparison on the SAME executed option.
                # A harmful association sleeps. The ring and other contexts are intact.
                on = decision.probability(decision.score, decision.side)
                off = decision.probability(decision.parent_score, decision.side)
                ctx.excess_error = max(0., ctx.excess_error + (on - success)**2 - (off - success)**2)
                if ctx.posterior is None:
                    ctx.value.update(decision.rule_feature, decision.side, success, delivered, close)
                if ctx.excess_error > 1.5:
                    if ctx.admission is not None:
                        ctx.admission.update(retired_after=self.interactions, excess_error=ctx.excess_error)
                    ctx.rule = None
                    ctx.recent.clear()
                    if self.ring_id is not None:
                        self.model.sleep_ring(self.ring_id)
            return
        if informative and self.cfg.growth != "none":
            ctx.recent.append(Sample(history, decision.side, success))
            self._propose(ctx)

