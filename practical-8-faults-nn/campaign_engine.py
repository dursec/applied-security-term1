#!/usr/bin/env python3
"""Framework code that expands declarative campaigns into concrete faults."""

from __future__ import annotations

import math
import random
import struct
from collections import defaultdict
from typing import Any, Iterable, Sequence

from campaign_types import (
    ALL,
    ANY,
    BALANCED,
    DIFFERENT_LAYER,
    DIFFERENT_PARAMETER,
    EXPONENT,
    LARGEST_CHANGE,
    LARGEST_MAGNITUDE,
    MANTISSA,
    ONE_TO_ZERO,
    RANDOM,
    SAME_LAYER_DIFFERENT_PARAMETER,
    SAME_PARAMETER_DIFFERENT_BIT,
    SIGN,
    ZERO_TO_ONE,
    BitFlip,
    DoubleFaultCampaign,
    FaultCampaign,
    FaultSet,
    FaultSpec,
)


Candidate = tuple[dict[str, Any], int]


def compact_bits(bits: str) -> str:
    """Return 32 binary digits from plain or sign|exponent|mantissa text."""
    compact = "".join(character for character in str(bits) if character in "01")
    if len(compact) != 32:
        raise ValueError("bits must contain exactly 32 binary digits")
    return compact


def bit_field(bit_index: int) -> str:
    """Return the FP32 field for an LSB-numbered bit index."""
    if isinstance(bit_index, bool) or not isinstance(bit_index, int):
        raise TypeError("bit_index must be an integer")
    if not 0 <= bit_index < 32:
        raise ValueError("bit_index must be between 0 and 31")
    if bit_index <= 22:
        return MANTISSA
    if bit_index <= 30:
        return EXPONENT
    return SIGN


def bit_direction(bits: str, bit_index: int) -> str:
    """Return the transition produced by flipping one clean FP32 bit."""
    bit_field(bit_index)
    old_bit = int(compact_bits(bits)[31 - bit_index])
    return ZERO_TO_ONE if old_bit == 0 else ONE_TO_ZERO


def _parameter_id(parameter: dict[str, Any]) -> Any:
    try:
        return parameter["id"]
    except KeyError as error:
        raise ValueError("catalogue entry has no id") from error


def _value(parameter: dict[str, Any]) -> float:
    try:
        return float(parameter["value"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("catalogue entry has no numeric value") from error


def _bits(parameter: dict[str, Any]) -> str:
    bits = parameter.get("bits")
    if bits is not None:
        return compact_bits(str(bits))
    raw = struct.unpack("<I", struct.pack("<f", _value(parameter)))[0]
    return f"{raw:032b}"


def _layer(parameter: dict[str, Any]) -> str:
    layer = parameter.get("layer")
    if layer is not None:
        return str(layer)
    tensor = str(parameter.get("tensor", ""))
    if tensor.endswith("_weights"):
        return tensor[: -len("_weights")]
    if tensor.endswith("_bias"):
        return tensor[: -len("_bias")]
    return tensor


def _parameter_type(parameter: dict[str, Any]) -> str:
    kind = parameter.get("tensor_kind")
    if kind is not None:
        return str(kind)
    tensor = str(parameter.get("tensor", ""))
    if tensor.endswith("_weights"):
        return "weight"
    if tensor.endswith("_bias"):
        return "bias"
    return tensor


def _parameter_sign(parameter: dict[str, Any]) -> str:
    sign = parameter.get("parameter_sign")
    if sign is not None:
        return str(sign)
    value = _value(parameter)
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def matches(
    parameter: dict[str, Any],
    bit_index: int,
    fault: FaultSpec,
) -> bool:
    """Return whether one clean parameter-bit pair satisfies a fault spec."""
    if not isinstance(parameter, dict):
        raise TypeError("catalogue entries must be dictionaries")
    if not isinstance(fault, FaultSpec):
        raise TypeError("fault must be a FaultSpec")
    if not 0 <= bit_index < 32:
        return False

    checks = (
        (fault.fp32_field, bit_field(bit_index)),
        (fault.bit_direction, bit_direction(_bits(parameter), bit_index)),
        (fault.layer, _layer(parameter)),
        (fault.parameter_type, _parameter_type(parameter)),
        (fault.parameter_sign, _parameter_sign(parameter)),
    )
    if any(required != ANY and required != actual for required, actual in checks):
        return False
    if fault.bit_positions != ANY and bit_index not in fault.bit_positions:
        return False
    return True


def enumerate_candidates(
    catalog: Sequence[dict[str, Any]],
    fault: FaultSpec,
) -> list[Candidate]:
    """Return every eligible parameter-bit pair in stable order."""
    candidates = [
        (parameter, bit_index)
        for parameter in catalog
        for bit_index in range(32)
        if matches(parameter, bit_index, fault)
    ]
    candidates.sort(key=lambda item: (str(_parameter_id(item[0])), item[1]))
    return candidates


def value_after_flip(parameter: dict[str, Any], bit_index: int) -> float:
    """Return the FP32 value after flipping one clean bit."""
    bit_field(bit_index)
    raw = int(_bits(parameter), 2) ^ (1 << bit_index)
    return struct.unpack(">f", raw.to_bytes(4, "big"))[0]


def _group_key(parameter: dict[str, Any], bit_index: int) -> tuple[str, ...]:
    return (
        _layer(parameter),
        _parameter_type(parameter),
        _parameter_sign(parameter),
        bit_field(bit_index),
        bit_direction(_bits(parameter), bit_index),
    )


def _balanced(
    candidates: Iterable[Candidate],
    count: int,
    seed: int,
) -> list[Candidate]:
    groups: dict[tuple[str, ...], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        groups[_group_key(*candidate)].append(candidate)

    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)

    selected: list[Candidate] = []
    keys = sorted(groups)
    while len(selected) < count:
        made_progress = False
        for key in keys:
            if groups[key]:
                selected.append(groups[key].pop())
                made_progress = True
                if len(selected) == count:
                    break
        if not made_progress:
            break
    return selected


def _targeted(candidates: Iterable[Candidate], selection: str) -> list[Candidate]:
    scored = []
    for parameter, bit_index in candidates:
        before = _value(parameter)
        after = value_after_flip(parameter, bit_index)
        if not math.isfinite(after):
            continue
        magnitude = abs(after)
        change = abs(after - before)
        primary, secondary = (
            (change, magnitude)
            if selection == LARGEST_CHANGE
            else (magnitude, change)
        )
        scored.append(
            (
                primary,
                secondary,
                str(_parameter_id(parameter)),
                bit_index,
                parameter,
            )
        )
    scored.sort(key=lambda item: item[:4], reverse=True)
    return [
        (parameter, bit_index)
        for _, _, _, bit_index, parameter in scored
    ]


def _select(
    candidates: Sequence[Candidate],
    selection: str,
    count: int,
    seed: int,
) -> list[Candidate]:
    if count <= 0:
        raise ValueError("count must be positive")
    if not candidates:
        raise ValueError("the fault specification matched no parameter bits")
    limit = min(count, len(candidates))

    if selection == ALL:
        return list(candidates[:limit])
    if selection == RANDOM:
        return random.Random(seed).sample(list(candidates), limit)
    if selection == BALANCED:
        return _balanced(candidates, limit, seed)
    if selection in (LARGEST_CHANGE, LARGEST_MAGNITUDE):
        ranked = _targeted(candidates, selection)
        if len(ranked) < limit:
            raise ValueError("not enough finite candidates for targeted selection")
        return ranked[:limit]
    raise ValueError(f"unknown selection: {selection}")


def build_single_trials(
    catalog: Sequence[dict[str, Any]],
    campaign: FaultCampaign,
) -> list[FaultSet]:
    """Expand one student campaign into concrete single-fault trials."""
    if not isinstance(campaign, FaultCampaign):
        raise TypeError("campaign must be a FaultCampaign")
    candidates = enumerate_candidates(catalog, campaign.fault)
    if len(candidates) < campaign.trials:
        raise ValueError(
            f"{campaign.name} matched {len(candidates)} candidates but requests "
            f"{campaign.trials} trials"
        )
    chosen = _select(
        candidates,
        campaign.selection,
        campaign.trials,
        campaign.seed,
    )
    return [
        FaultSet((BitFlip(_parameter_id(parameter), bit_index),))
        for parameter, bit_index in chosen
    ]


def second_fault_candidates(
    catalog: Sequence[dict[str, Any]],
    anchor: BitFlip,
    second_fault: FaultSpec,
    relation: str,
) -> list[Candidate]:
    """Return eligible second faults satisfying their relation to the anchor."""
    by_id = {_parameter_id(parameter): parameter for parameter in catalog}
    if anchor.parameter_id not in by_id:
        raise ValueError("anchor parameter is absent from the catalogue")
    anchor_layer = _layer(by_id[anchor.parameter_id])

    accepted: list[Candidate] = []
    for parameter, bit_index in enumerate_candidates(catalog, second_fault):
        parameter_id = _parameter_id(parameter)
        if parameter_id == anchor.parameter_id and bit_index == anchor.bit_index:
            continue

        same_parameter = parameter_id == anchor.parameter_id
        same_layer = _layer(parameter) == anchor_layer
        relation_matches = {
            SAME_PARAMETER_DIFFERENT_BIT: same_parameter,
            SAME_LAYER_DIFFERENT_PARAMETER: same_layer and not same_parameter,
            DIFFERENT_PARAMETER: not same_parameter,
            DIFFERENT_LAYER: not same_layer,
        }.get(relation)
        if relation_matches is None:
            raise ValueError(f"unknown relation: {relation}")
        if relation_matches:
            accepted.append((parameter, bit_index))
    return accepted


def select_second_faults(
    catalog: Sequence[dict[str, Any]],
    anchor: BitFlip,
    campaign: DoubleFaultCampaign,
) -> list[BitFlip]:
    """Expand a student's second-fault configuration into concrete flips."""
    if not isinstance(campaign, DoubleFaultCampaign):
        raise TypeError("campaign must be a DoubleFaultCampaign")
    candidates = second_fault_candidates(
        catalog,
        anchor,
        campaign.second_fault,
        campaign.relation,
    )
    chosen = _select(
        candidates,
        campaign.selection,
        campaign.trials,
        campaign.seed,
    )
    return [
        BitFlip(_parameter_id(parameter), bit_index)
        for parameter, bit_index in chosen
    ]
