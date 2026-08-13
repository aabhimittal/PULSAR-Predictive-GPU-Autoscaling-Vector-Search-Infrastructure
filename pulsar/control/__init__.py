"""Predictive control plane: queueing models, scaling policy, controller,
and the industrial guardrails around them."""

from pulsar.control.queueing import (
    GpuBatchModel,
    erlang_b,
    erlang_c,
    required_replicas_for_slo,
)
from pulsar.control.policy import ScalingDecision, ScalingPolicy
from pulsar.control.controller import PlaneSpec, PredictiveAutoscaler
from pulsar.control.guardrails import RegimeDetector, SanitizedSignal, SignalSanitizer
from pulsar.control.budget import ErrorBudget
from pulsar.control.spotmix import MixDecision, PreemptiblePool, SpotMixPlanner
from pulsar.control.degradation import AdaptiveEfController

__all__ = [
    "GpuBatchModel",
    "erlang_b",
    "erlang_c",
    "required_replicas_for_slo",
    "ScalingDecision",
    "ScalingPolicy",
    "PlaneSpec",
    "PredictiveAutoscaler",
    "SignalSanitizer",
    "SanitizedSignal",
    "RegimeDetector",
    "ErrorBudget",
    "SpotMixPlanner",
    "MixDecision",
    "PreemptiblePool",
    "AdaptiveEfController",
]
