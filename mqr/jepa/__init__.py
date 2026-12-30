"""MQR x JEPA fusion modules: SADL, orthogonal memory, INTACT world model, MuJoCo TwoRoom, and continual control."""

from __future__ import annotations

from .sadl import (
    SupplyAndDemandLoss,
    demand_regularizer,
    effective_rank,
    excitation,
    shuffled_transmission_null,
    transmission,
)
from .memory import (
    FixedBufferMemory,
    GRUMemory,
    NoMemory,
    OrthogonalRingMemory,
    RecurrentMemoryBase,
    ShiftRegisterMemory,
    build_memory,
    decompose_decision_risk,
    pair_separation_loss,
)
from .mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    TwoRoomEpisode,
    generate_tworoom_continual_stream,
    generate_tworoom_quartet_dataset,
    verify_tworoom_quartets,
)
from .world_model import MQRJEPAWorldModel, WorldModelConfig
from .continual import (
    AnchorSet,
    ContinualConfig,
    ContinualMQRJEPAController,
    CandidateUtilityWeights,
    evaluate_go24_cumulative_admission,
)

__all__ = [
    "SupplyAndDemandLoss",
    "demand_regularizer",
    "effective_rank",
    "excitation",
    "shuffled_transmission_null",
    "transmission",
    "FixedBufferMemory",
    "GRUMemory",
    "NoMemory",
    "OrthogonalRingMemory",
    "RecurrentMemoryBase",
    "ShiftRegisterMemory",
    "build_memory",
    "decompose_decision_risk",
    "pair_separation_loss",
    "MuJoCoTwoRoomEnv",
    "TwoRoomConfig",
    "TwoRoomEpisode",
    "generate_tworoom_continual_stream",
    "generate_tworoom_quartet_dataset",
    "verify_tworoom_quartets",
    "MQRJEPAWorldModel",
    "WorldModelConfig",
    "AnchorSet",
    "ContinualConfig",
    "ContinualMQRJEPAController",
    "CandidateUtilityWeights",
    "evaluate_go24_cumulative_admission",
]
