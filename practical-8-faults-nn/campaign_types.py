#!/usr/bin/env python3
"""Declarative fault-campaign types and the options students may choose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple, Union


# Wildcard
ANY = "any"
ALL_BITS = tuple(range(32))

# FP32 fields
SIGN = "sign"
EXPONENT = "exponent"
MANTISSA = "mantissa"

# Bit directions
ZERO_TO_ONE = "0->1"
ONE_TO_ZERO = "1->0"

# Model locations
HIDDEN = "hidden"
OUTPUT = "output"
WEIGHT = "weight"
BIAS = "bias"

# Clean parameter signs
POSITIVE = "positive"
NEGATIVE = "negative"
ZERO = "zero"

# Candidate-selection policies
RANDOM = "random"
BALANCED = "balanced"
LARGEST_CHANGE = "largest-change"
LARGEST_MAGNITUDE = "largest-magnitude"
ALL = "all"

# Relationships between the fixed first fault and a second fault
SAME_PARAMETER_DIFFERENT_BIT = "same_parameter_different_bit"
SAME_LAYER_DIFFERENT_PARAMETER = "same_layer_different_parameter"
DIFFERENT_PARAMETER = "different_parameter"
DIFFERENT_LAYER = "different_layer"


ParameterId = Union[int, str]
BitPositions = Union[str, Tuple[int, ...]]


_FIELDS = {ANY, SIGN, EXPONENT, MANTISSA}
_DIRECTIONS = {ANY, ZERO_TO_ONE, ONE_TO_ZERO}
_LAYERS = {ANY, HIDDEN, OUTPUT}
_PARAMETER_TYPES = {ANY, WEIGHT, BIAS}
_PARAMETER_SIGNS = {ANY, POSITIVE, NEGATIVE, ZERO}
_SINGLE_SELECTIONS = {
    RANDOM,
    BALANCED,
    LARGEST_CHANGE,
    LARGEST_MAGNITUDE,
}
_DOUBLE_SELECTIONS = _SINGLE_SELECTIONS | {ALL}
_RELATIONS = {
    SAME_PARAMETER_DIFFERENT_BIT,
    SAME_LAYER_DIFFERENT_PARAMETER,
    DIFFERENT_PARAMETER,
    DIFFERENT_LAYER,
}


def _require_option(name: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of: {choices}")


def _validate_filter(
    fp32_field: str,
    bit_direction: str,
    bit_positions: BitPositions,
    layer: str,
    parameter_type: str,
    parameter_sign: str,
) -> None:
    _require_option("fp32_field", fp32_field, _FIELDS)
    _require_option("bit_direction", bit_direction, _DIRECTIONS)
    _require_option("layer", layer, _LAYERS)
    _require_option("parameter_type", parameter_type, _PARAMETER_TYPES)
    _require_option("parameter_sign", parameter_sign, _PARAMETER_SIGNS)

    if bit_positions == ANY:
        return
    if not isinstance(bit_positions, tuple) or not bit_positions:
        raise ValueError("bit_positions must be ANY or a non-empty tuple")
    if any(
        isinstance(index, bool) or not isinstance(index, int)
        for index in bit_positions
    ):
        raise TypeError("every bit position must be an integer")
    if any(not 0 <= index < 32 for index in bit_positions):
        raise ValueError("bit positions must be between 0 and 31")
    if len(set(bit_positions)) != len(bit_positions):
        raise ValueError("bit_positions cannot contain duplicates")

    field_ranges = {
        SIGN: {31},
        EXPONENT: set(range(23, 31)),
        MANTISSA: set(range(23)),
    }
    if fp32_field != ANY and not set(bit_positions) <= field_ranges[fp32_field]:
        raise ValueError(
            f"bit_positions contains a bit outside the {fp32_field} field"
        )


@dataclass(frozen=True)
class BitFlip:
    """One concrete FP32 bit flip sent to the service."""

    parameter_id: ParameterId
    bit_index: int

    def __post_init__(self) -> None:
        if isinstance(self.bit_index, bool) or not isinstance(self.bit_index, int):
            raise TypeError("bit_index must be an integer")
        if not 0 <= self.bit_index < 32:
            raise ValueError("bit_index must be between 0 and 31")

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_id": self.parameter_id,
            "bit_index": self.bit_index,
        }


@dataclass(frozen=True)
class FaultSet:
    """The one or two concrete flips present during one evaluation."""

    flips: Tuple[BitFlip, ...]

    def __post_init__(self) -> None:
        if len(self.flips) not in (1, 2):
            raise ValueError("a fault set must contain one or two flips")
        if len(set(self.flips)) != len(self.flips):
            raise ValueError("a parameter bit cannot be listed twice")

    def to_dict(self) -> dict[str, Any]:
        return {"faults": [flip.to_dict() for flip in self.flips]}


@dataclass(frozen=True)
class FaultSpec:
    """Eligible locations for one fault."""

    fp32_field: str = ANY
    bit_direction: str = ANY
    bit_positions: BitPositions = ANY
    layer: str = ANY
    parameter_type: str = ANY
    parameter_sign: str = ANY

    def __post_init__(self) -> None:
        _validate_filter(
            self.fp32_field,
            self.bit_direction,
            self.bit_positions,
            self.layer,
            self.parameter_type,
            self.parameter_sign,
        )


@dataclass(frozen=True)
class FaultCampaign:
    """A single-fault experiment described only by fault-model choices."""

    name: str
    fp32_field: str = ANY
    bit_direction: str = ANY
    bit_positions: BitPositions = ANY
    layer: str = ANY
    parameter_type: str = ANY
    parameter_sign: str = ANY
    selection: str = BALANCED
    trials: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("campaign name cannot be empty")
        _validate_filter(
            self.fp32_field,
            self.bit_direction,
            self.bit_positions,
            self.layer,
            self.parameter_type,
            self.parameter_sign,
        )
        _require_option("selection", self.selection, _SINGLE_SELECTIONS)
        if isinstance(self.trials, bool) or not isinstance(self.trials, int):
            raise TypeError("trials must be an integer")
        if self.trials <= 0:
            raise ValueError("trials must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
    @property
    def fault(self) -> FaultSpec:
        return FaultSpec(
            fp32_field=self.fp32_field,
            bit_direction=self.bit_direction,
            bit_positions=self.bit_positions,
            layer=self.layer,
            parameter_type=self.parameter_type,
            parameter_sign=self.parameter_sign,
        )


@dataclass(frozen=True)
class BitSweepCampaign:
    """A paired scan of selected parameter locations across bit positions."""

    name: str
    bit_positions: Tuple[int, ...] = ALL_BITS
    layer: str = ANY
    parameter_type: str = ANY
    parameter_sign: str = ANY
    trials_per_position: int = 6
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("sweep name cannot be empty")
        _validate_filter(
            ANY,
            ANY,
            self.bit_positions,
            self.layer,
            self.parameter_type,
            self.parameter_sign,
        )
        if (
            isinstance(self.trials_per_position, bool)
            or not isinstance(self.trials_per_position, int)
        ):
            raise TypeError("trials_per_position must be an integer")
        if self.trials_per_position <= 0:
            raise ValueError("trials_per_position must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")

@dataclass(frozen=True)
class DoubleFaultCampaign:
    """A fixed service anchor plus a declarative second-fault search."""

    case: str
    second_fault: FaultSpec
    relation: str
    selection: str = ALL
    trials: int = 64
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.case, str) or not self.case.strip():
            raise ValueError("case cannot be empty")
        if not isinstance(self.second_fault, FaultSpec):
            raise TypeError("second_fault must be a FaultSpec")
        _require_option("relation", self.relation, _RELATIONS)
        _require_option("selection", self.selection, _DOUBLE_SELECTIONS)
        if isinstance(self.trials, bool) or not isinstance(self.trials, int):
            raise TypeError("trials must be an integer")
        if self.trials <= 0:
            raise ValueError("trials must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")


# Names used in the student notebook. The original names remain available for
# instructor scripts written against earlier versions of the lab.
BitExperiment = BitSweepCampaign
FaultExperiment = FaultCampaign
DoubleFaultExperiment = DoubleFaultCampaign
