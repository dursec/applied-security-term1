#!/usr/bin/env python3
"""Offline notebook interface for the FIA-NN practical.

The public objects in this module keep model loading, FP32 manipulation,
inference, result tables, and plotting out of the students' code.  Students
describe fault conditions and implement one short, query-limited search.
"""

from __future__ import annotations

import csv
import html
import inspect
import json
import math
import random
import statistics
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from campaign_engine import (
    bit_direction,
    bit_field,
    build_single_trials,
    enumerate_candidates,
    select_second_faults,
    value_after_flip,
)
from campaign_types import (
    ALL,
    ALL_BITS,
    ANY,
    BALANCED,
    BIAS,
    DIFFERENT_LAYER,
    DIFFERENT_PARAMETER,
    EXPONENT,
    HIDDEN,
    LARGEST_CHANGE,
    LARGEST_MAGNITUDE,
    MANTISSA,
    NEGATIVE,
    ONE_TO_ZERO,
    OUTPUT,
    POSITIVE,
    RANDOM,
    SAME_LAYER_DIFFERENT_PARAMETER,
    SAME_PARAMETER_DIFFERENT_BIT,
    SIGN,
    WEIGHT,
    ZERO,
    ZERO_TO_ONE,
    BitFlip,
    BitExperiment,
    BitSweepCampaign,
    DoubleFaultCampaign,
    DoubleFaultExperiment,
    FaultCampaign,
    FaultExperiment,
    FaultSet,
    FaultSpec,
)


_HERE = Path(__file__).resolve().parent
_DEFAULT_ARTIFACT_DIR = _HERE / "artifacts"
_MODEL_FILE = "lenet5_classifier.npz"
_TEST_FILE = "mnist_c5_test_features.npz"
_EXAMPLE_FILE = "mnist_examples.npz"
_CONFIG_FILE = "lab_config.json"


def _numpy():
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover - dependency message
        raise RuntimeError(
            "NumPy is required. Install the lab requirements first."
        ) from error
    return np


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - dependency message
        raise RuntimeError(
            "Matplotlib is required for plots. Install the lab requirements first."
        ) from error
    return plt


def _p90(values: Sequence[float]) -> float:
    """Return the nearest-rank 90th percentile without another dependency."""
    if not values:
        return math.nan
    ordered = sorted(float(value) for value in values)
    return ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]


def _float32_bits(value: float) -> str:
    raw = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    bits = f"{raw:032b}"
    return f"{bits[0]}|{bits[1:9]}|{bits[9:]}"


def _flip_value(value: float, bit_index: int) -> float:
    raw = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    raw ^= 1 << bit_index
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def _visible_items(row: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    for key, value in row.items():
        if not str(key).startswith("_"):
            yield str(key), value


class ResultTable:
    """A small list-of-records table that displays cleanly in notebooks."""

    def __init__(self, rows: Iterable[Mapping[str, Any]] = ()) -> None:
        self._rows = [dict(row) for row in rows]

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._rows)

    def __getitem__(self, item):
        if isinstance(item, str):
            return [row.get(item) for row in self._rows]
        if isinstance(item, slice):
            return ResultTable(self._rows[item])
        return self._rows[item]

    @property
    def rows(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(row) for row in self._rows)

    @property
    def columns(self) -> tuple[str, ...]:
        seen: list[str] = []
        for row in self._rows:
            for key, _ in _visible_items(row):
                if key not in seen:
                    seen.append(key)
        return tuple(seen)

    def head(self, count: int = 5) -> "ResultTable":
        if count < 0:
            raise ValueError("count cannot be negative")
        return ResultTable(self._rows[:count])

    def where(self, **conditions: Any) -> "ResultTable":
        return ResultTable(
            row
            for row in self._rows
            if all(row.get(key) == value for key, value in conditions.items())
        )

    def to_csv(self, path: str | Path) -> Path:
        output = Path(path)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writeheader()
            for row in self._rows:
                writer.writerow({key: row.get(key) for key in self.columns})
        return output

    @staticmethod
    def _format(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    def _repr_html_(self) -> str:
        if not self._rows:
            return "<p><em>No rows</em></p>"
        columns = self.columns
        header = "".join(f"<th>{html.escape(key)}</th>" for key in columns)
        body = []
        for row in self._rows:
            cells = "".join(
                f"<td>{html.escape(self._format(row.get(key, '')))}</td>"
                for key in columns
            )
            body.append(f"<tr>{cells}</tr>")
        return (
            '<table style="font-size: 0.9em"><thead><tr>'
            + header
            + "</tr></thead><tbody>"
            + "".join(body)
            + "</tbody></table>"
        )

    def __repr__(self) -> str:
        if not self._rows:
            return "ResultTable([])"
        preview = [dict(_visible_items(row)) for row in self._rows[:5]]
        suffix = "" if len(self._rows) <= 5 else f", ... ({len(self._rows)} rows)"
        return f"ResultTable({preview!r}{suffix})"


@dataclass(frozen=True)
class AttackCandidate:
    """One finite concrete flip returned by a targeted oracle."""

    flip: BitFlip
    layer: str
    parameter_type: str
    parameter_sign: str
    clean_value: float
    faulted_value: float
    fp32_field: str
    bit_direction: str

    @property
    def fault(self) -> BitFlip:
        """Alias retained for code that calls a concrete flip a fault."""
        return self.flip

    @property
    def parameter_id(self):
        return self.flip.parameter_id

    @property
    def bit_index(self) -> int:
        return self.flip.bit_index


@dataclass(frozen=True)
class AttackResult:
    """The measured result of a query to the targeted oracle."""

    fault: BitFlip
    accuracy: float
    target_class: int
    target_rate: float
    prediction_counts: tuple[int, ...]
    predictions_changed: int
    queries_used: int
    clean_value: float
    faulted_value: float
    relative_accuracy_drop: float

    @property
    def flip(self) -> BitFlip:
        return self.fault

    @property
    def rad(self) -> float:
        return self.relative_accuracy_drop


class TargetOracle:
    """A query-limited view of concrete single faults for one target class."""

    def __init__(self, lab: "Lab", target_class: int, query_limit: int) -> None:
        if isinstance(target_class, bool) or not isinstance(target_class, int):
            raise TypeError("target_class must be an integer")
        if not 0 <= target_class < lab.class_count:
            raise ValueError(f"target_class must be between 0 and {lab.class_count - 1}")
        if isinstance(query_limit, bool) or not isinstance(query_limit, int):
            raise TypeError("query_limit must be an integer")
        if query_limit <= 0:
            raise ValueError("query_limit must be positive")
        self._lab = lab
        self.target_class = target_class
        self.query_limit = query_limit
        self._queries_used = 0
        self._cache: dict[BitFlip, AttackResult] = {}

    @property
    def queries_used(self) -> int:
        return self._queries_used

    @property
    def queries_left(self) -> int:
        return self.query_limit - self._queries_used

    def parameters(self) -> ResultTable:
        """Return the parameter catalogue without exposing model arrays."""
        return self._lab.parameters()

    def candidates(self, spec: FaultSpec) -> tuple[AttackCandidate, ...]:
        """Return finite candidate flips in stable parameter/bit order."""
        if not isinstance(spec, FaultSpec):
            raise TypeError("spec must be a FaultSpec")
        candidates = []
        for parameter, bit_index in enumerate_candidates(self._lab._catalog, spec):
            candidate = self._lab._make_candidate(parameter, bit_index)
            if math.isfinite(candidate.faulted_value):
                candidates.append(candidate)

        return tuple(candidates)

    def test(self, candidate: BitFlip | AttackCandidate) -> AttackResult:
        """Spend one query to measure a candidate fault."""
        flip = candidate.flip if isinstance(candidate, AttackCandidate) else candidate
        if not isinstance(flip, BitFlip):
            raise TypeError("candidate must be a BitFlip or AttackCandidate")
        if self._queries_used >= self.query_limit:
            raise RuntimeError(
                f"query limit reached ({self.query_limit}); return the best flip found"
            )
        self._queries_used += 1
        result = self._lab._attack_result(
            flip,
            target_class=self.target_class,
            queries_used=self._queries_used,
        )
        self._cache[flip] = result
        return result

    def result_for(self, flip: BitFlip) -> AttackResult | None:
        return self._cache.get(flip)

    def help(self) -> None:
        print(
            "oracle.candidates(FaultSpec(...)) lists matching bit flips without "
            "testing the model. oracle.test(candidate) tests one flip. "
            "result.target_rate is the fraction predicted as your chosen digit; "
            "result.accuracy is the fraction predicted correctly."
        )
        print(
            f"Chosen digit: {self.target_class}; at most {self.query_limit} tests. "
            "oracle.queries_left gives the number of tests remaining."
        )


class Lab:
    """Loaded classifier head, fixed test set, and notebook operations."""

    _TENSOR_NAMES = (
        "hidden_weights",
        "hidden_bias",
        "output_weights",
        "output_bias",
    )

    def __init__(
        self,
        arrays: Mapping[str, Any],
        features: Any,
        labels: Any,
        example_images: Any,
        example_labels: Any,
        config: Mapping[str, Any],
        artifact_dir: Path,
        example_test_indices: Any = None,
    ) -> None:
        np = _numpy()
        self._arrays = {
            name: np.asarray(arrays[name], dtype=np.float32).copy()
            for name in self._TENSOR_NAMES
        }
        self._features = np.asarray(features, dtype=np.float32).copy()
        self._labels = np.asarray(labels, dtype=np.int64).copy()
        self._example_images = np.asarray(example_images).copy()
        self._example_labels = np.asarray(example_labels, dtype=np.int64).copy()
        self._example_test_indices = (
            None if example_test_indices is None
            else np.asarray(example_test_indices, dtype=np.int64).copy()
        )
        self.config = dict(config)
        self.artifact_dir = Path(artifact_dir)
        self._validate_artifacts()
        self._catalog = self._build_catalog()
        self._by_id = {parameter["id"]: parameter for parameter in self._catalog}
        self._clean_predictions, self._clean_hidden_before, self._clean_hidden = (
            self._predict_with(self._arrays, include_hidden=True)
        )
        self._clean_accuracy = float(
            np.mean(self._clean_predictions == self._labels)
        )
        configured_accuracy = self.config.get("clean_accuracy")
        if configured_accuracy is not None and not math.isclose(
            self._clean_accuracy,
            float(configured_accuracy),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "lab_config.json clean_accuracy does not match the bundled model"
            )

    @classmethod
    def load(cls, artifact_dir: str | Path | None = None) -> "Lab":
        """Load the fixed offline artifacts bundled with the exercise."""
        np = _numpy()
        directory = (
            Path(artifact_dir).expanduser().resolve()
            if artifact_dir is not None
            else _DEFAULT_ARTIFACT_DIR
        )
        required = (_MODEL_FILE, _TEST_FILE, _EXAMPLE_FILE, _CONFIG_FILE)
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            listed = ", ".join(missing)
            raise FileNotFoundError(
                f"FIA-NN artifacts are incomplete in {directory}: missing {listed}"
            )

        with np.load(directory / _MODEL_FILE, allow_pickle=False) as model:
            model_keys = set(model.files)
            expected = set(cls._TENSOR_NAMES)
            if model_keys != expected:
                raise ValueError(
                    f"{_MODEL_FILE} must contain {sorted(expected)}, got "
                    f"{sorted(model_keys)}"
                )
            arrays = {name: model[name].copy() for name in cls._TENSOR_NAMES}
        with np.load(directory / _TEST_FILE, allow_pickle=False) as test:
            if set(test.files) != {"features", "labels"}:
                raise ValueError(
                    f"{_TEST_FILE} must contain only features and labels"
                )
            features = test["features"].copy()
            labels = test["labels"].copy()
        with np.load(directory / _EXAMPLE_FILE, allow_pickle=False) as examples:
            if set(examples.files) != {"images", "labels", "test_indices"}:
                raise ValueError(
                    f"{_EXAMPLE_FILE} must contain images, labels and test_indices"
                )
            example_images = examples["images"].copy()
            example_labels = examples["labels"].copy()
            example_test_indices = examples["test_indices"].copy()
        try:
            config = json.loads((directory / _CONFIG_FILE).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{_CONFIG_FILE} is not valid JSON") from error
        if not isinstance(config, dict):
            raise ValueError(f"{_CONFIG_FILE} must contain a JSON object")
        return cls(
            arrays,
            features,
            labels,
            example_images,
            example_labels,
            config,
            directory,
            example_test_indices,
        )

    def _validate_artifacts(self) -> None:
        np = _numpy()
        hidden_weights = self._arrays["hidden_weights"]
        hidden_bias = self._arrays["hidden_bias"]
        output_weights = self._arrays["output_weights"]
        output_bias = self._arrays["output_bias"]
        if hidden_weights.ndim != 2:
            raise ValueError("hidden_weights must be a two-dimensional array")
        hidden_units, feature_count = hidden_weights.shape
        if hidden_bias.shape != (hidden_units,):
            raise ValueError("hidden_bias shape does not match hidden_weights")
        if output_weights.ndim != 2 or output_weights.shape[1] != hidden_units:
            raise ValueError("output_weights shape does not match hidden layer")
        if output_bias.shape != (output_weights.shape[0],):
            raise ValueError("output_bias shape does not match output_weights")
        if self._features.ndim != 2 or self._features.shape[1] != feature_count:
            raise ValueError("test feature shape does not match hidden_weights")
        if self._labels.shape != (self._features.shape[0],):
            raise ValueError("test labels do not match test features")
        if self._example_images.ndim != 3:
            raise ValueError("example images must have shape (examples, height, width)")
        if self._example_labels.shape != (self._example_images.shape[0],):
            raise ValueError("example labels do not match example images")
        if self._example_test_indices is not None:
            indices = self._example_test_indices
            if indices.shape != self._example_labels.shape:
                raise ValueError("example test indices do not match example images")
            if np.any(indices < 0) or np.any(indices >= len(self._labels)):
                raise ValueError("example test indices are outside the test set")
            if len(np.unique(indices)) != len(indices):
                raise ValueError("example test indices must be unique")
            if not np.array_equal(self._labels[indices], self._example_labels):
                raise ValueError("example labels do not match their test-set rows")
        if not all(np.isfinite(array).all() for array in self._arrays.values()):
            raise ValueError("model arrays contain non-finite values")
        if not np.isfinite(self._features).all():
            raise ValueError("test features contain non-finite values")
        if self._features.shape[0] == 0:
            raise ValueError("the test set is empty")
        if np.any(self._labels < 0) or np.any(self._labels >= output_weights.shape[0]):
            raise ValueError("test labels are outside the model's class range")

    @staticmethod
    def _parameter_sign(value: float) -> str:
        if value > 0:
            return POSITIVE
        if value < 0:
            return NEGATIVE
        return ZERO

    def _build_catalog(self) -> list[dict[str, Any]]:
        catalog: list[dict[str, Any]] = []
        for tensor_name in self._TENSOR_NAMES:
            tensor = self._arrays[tensor_name]
            layer = HIDDEN if tensor_name.startswith("hidden") else OUTPUT
            parameter_type = WEIGHT if tensor_name.endswith("weights") else BIAS
            for index in _numpy().ndindex(tensor.shape):
                row = int(index[0])
                column = int(index[1]) if len(index) == 2 else None
                parameter_id = (
                    f"{tensor_name}[{row}][{column}]"
                    if column is not None
                    else f"{tensor_name}[{row}]"
                )
                value = float(tensor[index])
                catalog.append(
                    {
                        "id": parameter_id,
                        "tensor": tensor_name,
                        "tensor_kind": parameter_type,
                        "layer": layer,
                        "row": row,
                        "column": column,
                        "index": index,
                        "value": value,
                        "bits": _float32_bits(value),
                        "parameter_sign": self._parameter_sign(value),
                    }
                )
        return catalog

    @property
    def clean_accuracy(self) -> float:
        return self._clean_accuracy

    @property
    def test_size(self) -> int:
        return int(self._features.shape[0])

    @property
    def parameter_count(self) -> int:
        return len(self._catalog)

    @property
    def class_count(self) -> int:
        return int(self._arrays["output_bias"].shape[0])

    @property
    def model_id(self) -> str:
        return str(self.config.get("model_id", "unknown-model"))

    def _predict_with(self, arrays: Mapping[str, Any], include_hidden: bool = False):
        np = _numpy()
        hidden_before = (
            self._features @ arrays["hidden_weights"].T + arrays["hidden_bias"]
        )
        hidden = np.maximum(hidden_before, np.float32(0.0))
        logits = hidden @ arrays["output_weights"].T + arrays["output_bias"]
        predictions = np.argmax(logits, axis=1)
        if include_hidden:
            return predictions, hidden_before, hidden
        return predictions

    def _make_candidate(
        self, parameter: Mapping[str, Any], bit_index: int
    ) -> AttackCandidate:
        before = float(parameter["value"])
        after = value_after_flip(dict(parameter), bit_index)
        return AttackCandidate(
            flip=BitFlip(parameter["id"], bit_index),
            layer=str(parameter["layer"]),
            parameter_type=str(parameter["tensor_kind"]),
            parameter_sign=str(parameter["parameter_sign"]),
            clean_value=before,
            faulted_value=after,
            fp32_field=bit_field(bit_index),
            bit_direction=bit_direction(str(parameter["bits"]), bit_index),
        )

    def summary(self) -> dict[str, Any]:
        """Print and return the fixed experiment context."""
        details = {
            "model": self.model_id,
            "test_examples": self.test_size,
            "parameters_in_scope": self.parameter_count,
            "clean_accuracy": self.clean_accuracy,
            "classes": self.class_count,
        }
        print("Model: LeNet-5-style handwritten-digit classifier")
        print(
            f"Without faults: {int(round(self.clean_accuracy * self.test_size))} "
            f"correct predictions out of {self.test_size} "
            f"({self.clean_accuracy:.1%} accuracy)."
        )
        print(
            f"You can change bits in {self.parameter_count:,} stored weights "
            "and biases. Each test starts from the original model."
        )
        return details

    def show_architecture(self) -> ResultTable:
        """Show the two classifier layers included in the fault model."""
        hidden_weights = self._arrays["hidden_weights"]
        output_weights = self._arrays["output_weights"]
        rows = [
            {
                "location": HIDDEN,
                "operation": "dense + ReLU",
                "input_size": int(hidden_weights.shape[1]),
                "output_size": int(hidden_weights.shape[0]),
                "parameters": int(hidden_weights.size + self._arrays["hidden_bias"].size),
            },
            {
                "location": OUTPUT,
                "operation": "dense class scores",
                "input_size": int(output_weights.shape[1]),
                "output_size": int(output_weights.shape[0]),
                "parameters": int(output_weights.size + self._arrays["output_bias"].size),
            },
        ]
        table = ResultTable(rows)
        print(
            f"Saved LeNet-5 features ({hidden_weights.shape[1]}) → "
            f"hidden/ReLU ({hidden_weights.shape[0]}) → "
            f"output classes ({output_weights.shape[0]})"
        )
        return table

    def show_examples(self, count: int = 10):
        """Plot a small labelled sample from the fixed MNIST test source."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an integer")
        if count <= 0:
            raise ValueError("count must be positive")
        count = min(count, len(self._example_labels))
        plt = _pyplot()
        columns = min(5, count)
        rows = math.ceil(count / columns)
        figure, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2 * rows))
        axes_array = _numpy().atleast_1d(axes).ravel()
        for number, (axis, image, label) in enumerate(zip(
            axes_array, self._example_images[:count], self._example_labels[:count]
        )):
            axis.imshow(image, cmap="gray")
            title = f"Actual digit: {int(label)}"
            if self._example_test_indices is not None:
                prediction = self._clean_predictions[self._example_test_indices[number]]
                title += f"\nPrediction: {int(prediction)}"
            axis.set_title(title)
            axis.axis("off")
        for axis in axes_array[count:]:
            axis.axis("off")
        figure.suptitle("Predictions before any faults" if self._example_test_indices is not None
                        else "Examples from the MNIST test set")
        figure.tight_layout()
        return figure

    def example_parameter(self) -> str:
        """Return a stable parameter ID for the introductory inspection."""
        return "hidden_weights[0][0]"

    def describe_parameter(self, parameter: str | BitFlip | AttackCandidate) -> ResultTable:
        """Connect one parameter value to its FP32 fields and bit numbering."""
        if isinstance(parameter, AttackCandidate):
            parameter_id = parameter.parameter_id
        elif isinstance(parameter, BitFlip):
            parameter_id = parameter.parameter_id
        else:
            parameter_id = parameter
        if parameter_id not in self._by_id:
            raise ValueError(f"unknown parameter_id: {parameter_id}")
        item = self._by_id[parameter_id]
        bits = "".join(character for character in str(item["bits"]) if character in "01")
        row = {
            "parameter_id": item["id"],
            "layer": item["layer"],
            "parameter_type": item["tensor_kind"],
            "value": item["value"],
            "sign (bit 31)": bits[0],
            "exponent (bits 30..23)": bits[1:9],
            "mantissa (bits 22..0)": bits[9:],
        }
        return ResultTable([row])

    def parameters(self) -> ResultTable:
        """Return clean parameter metadata, never mutable model arrays."""
        return ResultTable(
            {
                "parameter_id": parameter["id"],
                "layer": parameter["layer"],
                "parameter_type": parameter["tensor_kind"],
                "parameter_sign": parameter["parameter_sign"],
                "value": parameter["value"],
                "bits": parameter["bits"],
            }
            for parameter in self._catalog
        )

    @staticmethod
    def _normalise_flips(
        faults: BitFlip | FaultSet | Sequence[BitFlip],
    ) -> tuple[BitFlip, ...]:
        if isinstance(faults, BitFlip):
            flips = (faults,)
        elif isinstance(faults, FaultSet):
            flips = faults.flips
        else:
            flips = tuple(faults)
        if len(flips) not in (1, 2):
            raise ValueError("provide one or two BitFlip objects")
        if any(not isinstance(flip, BitFlip) for flip in flips):
            raise TypeError("every fault must be a BitFlip")
        if len(set(flips)) != len(flips):
            raise ValueError("the same parameter bit cannot be flipped twice")
        return flips

    def _faulted_arrays(
        self, faults: BitFlip | FaultSet | Sequence[BitFlip]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Apply faults to fresh copies and report their stored-value changes."""
        np = _numpy()
        flips = self._normalise_flips(faults)
        arrays = {name: array.copy() for name, array in self._arrays.items()}
        grouped: dict[Any, list[int]] = {}
        for flip in flips:
            if flip.parameter_id not in self._by_id:
                raise ValueError(f"unknown parameter_id: {flip.parameter_id}")
            grouped.setdefault(flip.parameter_id, []).append(flip.bit_index)

        changes = []
        for parameter_id, bit_indices in grouped.items():
            parameter = self._by_id[parameter_id]
            before = float(parameter["value"])
            raw = struct.unpack("<I", struct.pack("<f", before))[0]
            for bit_index in bit_indices:
                raw ^= 1 << bit_index
            after = struct.unpack("<f", struct.pack("<I", raw))[0]
            if not math.isfinite(after):
                joined = ", ".join(str(index) for index in sorted(bit_indices))
                raise ValueError(
                    f"{parameter_id}, bit(s) {joined}, produces a non-finite value"
                )
            arrays[str(parameter["tensor"])][parameter["index"]] = np.float32(after)
            changes.append(
                {
                    "parameter_id": parameter_id,
                    "bit_indices": tuple(sorted(bit_indices)),
                    "before": before,
                    "after": after,
                }
            )
        return arrays, changes

    def evaluate_faults(
        self, faults: BitFlip | FaultSet | Sequence[BitFlip]
    ) -> dict[str, Any]:
        """Evaluate one or two bit flips from a clean copy of the model."""
        np = _numpy()
        flips = self._normalise_flips(faults)
        arrays, changes = self._faulted_arrays(flips)

        with np.errstate(over="ignore", invalid="ignore"):
            predictions = self._predict_with(arrays)
        counts = np.bincount(predictions, minlength=self.class_count)
        accuracy = float(np.mean(predictions == self._labels))
        relative_drop = (self.clean_accuracy - accuracy) / self.clean_accuracy
        changed = int(np.count_nonzero(predictions != self._clean_predictions))
        return {
            "faults": flips,
            "changes": tuple(changes),
            "accuracy": accuracy,
            "relative_accuracy_drop": relative_drop,
            "rad": relative_drop,
            "prediction_counts": tuple(int(value) for value in counts),
            "predictions_changed": changed,
            "changed_prediction_count": changed,
        }

    def compare_fault(self, fault: BitFlip) -> ResultTable:
        """Show the stored value and accuracy before and after one bit flip."""
        if not isinstance(fault, BitFlip):
            raise TypeError("fault must be a BitFlip")
        evaluation = self.evaluate_faults(fault)
        change = evaluation["changes"][0]
        rows = []
        for condition, value, accuracy in (
            ("before fault", change["before"], self.clean_accuracy),
            ("after fault", change["after"], evaluation["accuracy"]),
        ):
            rows.append({
                "condition": condition,
                "stored_value": value,
                "fp32_bits": _float32_bits(value),
                "correct_predictions": int(round(accuracy * self.test_size)),
                "total_predictions": self.test_size,
                "accuracy_percent": 100 * accuracy,
            })
        return ResultTable(rows)

    def plot_fault_predictions(self, fault: BitFlip, count: int = 4):
        """Show changed predictions for images with known test-set indices."""
        if not isinstance(fault, BitFlip):
            raise TypeError("fault must be a BitFlip")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        if self._example_test_indices is None:
            raise ValueError("example images need test_indices to show predictions")
        np = _numpy()
        arrays, _ = self._faulted_arrays(fault)
        with np.errstate(over="ignore", invalid="ignore"):
            faulted_predictions = self._predict_with(arrays)
        indices = self._example_test_indices
        clean = self._clean_predictions[indices]
        faulted = faulted_predictions[indices]
        changed = np.flatnonzero(clean != faulted)
        selected = changed[:count] if len(changed) else np.arange(min(count, len(indices)))
        plt = _pyplot()
        figure, axes = plt.subplots(1, len(selected), figsize=(3 * len(selected), 4.2))
        for number, (axis, index) in enumerate(zip(np.atleast_1d(axes), selected), start=1):
            axis.imshow(self._example_images[index], cmap="gray")
            axis.set_title(
                f"Example {number}\n"
                f"Actual digit: {self._example_labels[index]}\n"
                f"Prediction: {clean[index]} → {faulted[index]}"
            )
            axis.axis("off")
        figure.suptitle(
            "Examples whose predictions changed" if len(changed)
            else "No changed predictions among the stored example images"
        )
        figure.text(0.5, 0.025, "Prediction: before fault → after fault", ha="center", fontsize=10)
        figure.tight_layout(rect=(0, 0.06, 1, 0.91))
        return figure

    def _attack_result(
        self, flip: BitFlip, target_class: int, queries_used: int
    ) -> AttackResult:
        evaluation = self.evaluate_faults([flip])
        parameter = self._by_id[flip.parameter_id]
        after = _flip_value(float(parameter["value"]), flip.bit_index)
        counts = evaluation["prediction_counts"]
        return AttackResult(
            fault=flip,
            accuracy=evaluation["accuracy"],
            target_class=target_class,
            target_rate=counts[target_class] / self.test_size,
            prediction_counts=counts,
            predictions_changed=evaluation["predictions_changed"],
            queries_used=queries_used,
            clean_value=float(parameter["value"]),
            faulted_value=after,
            relative_accuracy_drop=evaluation["relative_accuracy_drop"],
        )

    @staticmethod
    def _parameter_row(parameter: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "parameter_id": parameter["id"],
            "layer": parameter["layer"],
            "parameter_type": parameter["tensor_kind"],
            "parameter_sign": parameter["parameter_sign"],
        }

    def run_bit_sweep(self, campaign: BitSweepCampaign) -> ResultTable:
        """Apply each requested bit to a paired set of clean parameters."""
        if not isinstance(campaign, BitSweepCampaign):
            raise TypeError("campaign must be a BitSweepCampaign")
        filter_spec = FaultSpec(
            layer=campaign.layer,
            parameter_type=campaign.parameter_type,
            parameter_sign=campaign.parameter_sign,
            bit_positions=(0,),
        )
        parameters = [
            parameter
            for parameter, _ in enumerate_candidates(self._catalog, filter_spec)
        ]
        if len(parameters) < campaign.trials_per_position:
            raise ValueError(
                f"{campaign.name} matched {len(parameters)} parameters but requests "
                f"{campaign.trials_per_position} paired trials"
            )
        chosen = random.Random(campaign.seed).sample(
            parameters, campaign.trials_per_position
        )
        rows = []
        for bit_index in campaign.bit_positions:
            for trial, parameter in enumerate(chosen, start=1):
                candidate = self._make_candidate(parameter, bit_index)
                row = {
                    "campaign": campaign.name,
                    "trial": trial,
                    **self._parameter_row(parameter),
                    "bit_index": bit_index,
                    "fp32_field": candidate.fp32_field,
                    "bit_direction": candidate.bit_direction,
                    "clean_value": candidate.clean_value,
                    "faulted_value": candidate.faulted_value,
                }
                try:
                    evaluation = self.evaluate_faults([candidate.flip])
                except ValueError as error:
                    if math.isfinite(candidate.faulted_value):
                        raise
                    row.update(
                        accuracy=math.nan,
                        relative_accuracy_drop=math.nan,
                        rad=math.nan,
                        status="non-finite value",
                    )
                else:
                    row.update(
                        accuracy=evaluation["accuracy"],
                        relative_accuracy_drop=evaluation[
                            "relative_accuracy_drop"
                        ],
                        rad=evaluation["relative_accuracy_drop"],
                        status="ok",
                    )
                row["_fault"] = candidate.flip
                rows.append(row)
        return ResultTable(rows)

    @staticmethod
    def _finite_column(rows: Iterable[Mapping[str, Any]], key: str) -> list[float]:
        return [
            float(row[key])
            for row in rows
            if row.get(key) is not None and math.isfinite(float(row[key]))
        ]

    def bit_sweep_summary(self, results: ResultTable) -> ResultTable:
        """Summarise each observed bit position and its sampled directions."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        if not results:
            raise ValueError("results are empty")

        rows = []
        for bit_index in sorted(set(results["bit_index"])):
            selected = [
                row for row in results if row["bit_index"] == bit_index
            ]
            drops = self._finite_column(selected, "relative_accuracy_drop")
            rows.append(
                {
                    "bit_index": bit_index,
                    "fp32_field": bit_field(bit_index),
                    "trials": len(selected),
                    "zero_to_one_trials": sum(
                        row.get("bit_direction") == ZERO_TO_ONE
                        for row in selected
                    ),
                    "one_to_zero_trials": sum(
                        row.get("bit_direction") == ONE_TO_ZERO
                        for row in selected
                    ),
                    "median_relative_drop": (
                        statistics.median(drops) if drops else math.nan
                    ),
                    "p90_relative_drop": _p90(drops),
                    "maximum_relative_drop": max(drops) if drops else math.nan,
                }
            )
        return ResultTable(rows)

    def plot_bit_sweep(self, results: ResultTable):
        """Plot typical and worst observed drops for each bit position."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        if not results:
            raise ValueError("results are empty")
        bit_positions = sorted(set(results["bit_index"]))
        median_drops = []
        p90_drops = []
        max_drops = []
        for bit_index in bit_positions:
            values = self._finite_column(
                (row for row in results if row["bit_index"] == bit_index),
                "relative_accuracy_drop",
            )
            median_drops.append(statistics.median(values) if values else math.nan)
            p90_drops.append(_p90(values))
            max_drops.append(max(values) if values else math.nan)

        plt = _pyplot()
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        axes[0].plot(bit_positions, median_drops, marker="o", label="median")
        axes[0].plot(bit_positions, p90_drops, marker=".", label="90th percentile")
        axes[0].plot(bit_positions, max_drops, alpha=0.7, label="maximum")
        axes[0].axvspan(0, 22, alpha=0.08, color="tab:blue", label="mantissa")
        axes[0].axvspan(23, 30, alpha=0.08, color="tab:orange", label="exponent")
        axes[0].axvline(31, alpha=0.25, color="tab:red")
        axes[0].set(
            xlabel="FP32 bit index (least-significant bit = 0)",
            ylabel="relative accuracy drop",
            title="Effect by bit position",
        )
        axes[0].legend(fontsize=8, ncol=2)

        for direction, marker in ((ZERO_TO_ONE, "o"), (ONE_TO_ZERO, "s")):
            xs = []
            ys = []
            for bit_index in bit_positions:
                values = self._finite_column(
                    (
                        row
                        for row in results
                        if row["bit_index"] == bit_index
                        and row["bit_direction"] == direction
                    ),
                    "relative_accuracy_drop",
                )
                if values:
                    xs.append(bit_index)
                    ys.append(statistics.median(values))
            axes[1].scatter(xs, ys, marker=marker, label=direction)
        axes[1].set(
            xlabel="FP32 bit index",
            ylabel="median relative accuracy drop",
            title="Observed flip directions\n(no marker = no sampled fault)",
        )
        axes[1].legend()
        figure.tight_layout()
        return figure

    def run_bit_tests(self, experiment: BitExperiment) -> ResultTable:
        """Try each selected bit on the same sample of parameters."""
        return self.run_bit_sweep(experiment)

    def bit_test_summary(self, results: ResultTable) -> ResultTable:
        """Report accuracy percentages and sample counts for each bit."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        if not results:
            raise ValueError("results are empty")
        rows = []
        for bit_index in sorted(set(results["bit_index"])):
            selected = [row for row in results if row["bit_index"] == bit_index]
            accuracy = self._finite_column(selected, "accuracy")
            rows.append({
                "bit_index": bit_index,
                "fp32_field": bit_field(bit_index),
                "trials": len(selected),
                "zero_to_one_trials": sum(row["bit_direction"] == ZERO_TO_ONE for row in selected),
                "one_to_zero_trials": sum(row["bit_direction"] == ONE_TO_ZERO for row in selected),
                "median_accuracy_percent": 100 * statistics.median(accuracy) if accuracy else math.nan,
                "minimum_accuracy_percent": 100 * min(accuracy) if accuracy else math.nan,
            })
        return ResultTable(rows)

    def plot_bit_tests(self, results: ResultTable, direction_bits: Sequence[int] = (25, 30)):
        """Show all bit positions and individual trials at selected positions."""
        summary = self.bit_test_summary(results)
        positions = summary["bit_index"]
        plt = _pyplot()
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        axes[0].plot(positions, summary["median_accuracy_percent"], marker="o", label="median accuracy")
        axes[0].plot(positions, summary["minimum_accuracy_percent"], marker=".", label="lowest accuracy")
        axes[0].axvspan(0, 22, alpha=0.08, color="tab:blue", label="mantissa")
        axes[0].axvspan(23, 30, alpha=0.08, color="tab:orange", label="exponent")
        axes[0].axvline(31, alpha=0.25, color="tab:red")
        axes[0].set(xlabel="Bit position (0 is the lowest bit)", ylabel="Accuracy (%)",
                    title="Which bits affect accuracy?")
        axes[0].axhline(100 * self.clean_accuracy, linestyle="--", color="black",
                       linewidth=1, label="without faults")
        axes[0].legend(fontsize=8, ncol=2)
        direction_bits = tuple(dict.fromkeys(direction_bits))
        tick_labels = [""] * (2 * len(direction_bits))
        for offset, (direction, marker, color) in enumerate((
            (ZERO_TO_ONE, "o", "tab:blue"), (ONE_TO_ZERO, "s", "tab:orange")
        )):
            xs, ys = [], []
            for group, bit_index in enumerate(direction_bits):
                position = 2 * group + offset
                values = self._finite_column(
                    (row for row in results if row["bit_index"] == bit_index
                     and row["bit_direction"] == direction), "accuracy")
                tick_labels[position] = f"Bit {bit_index}\n{direction}\n{len(values)} tests"
                if values:
                    spread = _numpy().linspace(-0.17, 0.17, len(values)) if len(values) > 1 else [0]
                    xs.extend(position + float(shift) for shift in spread)
                    ys.extend(100 * value for value in values)
                    axes[1].plot([position - 0.25, position + 0.25],
                                 [100 * statistics.median(values)] * 2,
                                 color="0.3", linewidth=2, zorder=2)
            axes[1].scatter(xs, ys, marker=marker, color=color, s=35,
                            alpha=0.8, zorder=3, label=f"{direction}: one fault")
        axes[1].plot([], [], color="0.3", linewidth=2, label="median accuracy")
        axes[1].axhline(100 * self.clean_accuracy, linestyle="--", color="black",
                       linewidth=1, label=f"without faults ({self.clean_accuracy:.1%})")
        axes[1].set_xticks(range(len(tick_labels)), labels=tick_labels)
        axes[1].set_xlim(-0.5, len(tick_labels) - 0.5)
        axes[1].set(ylabel="Accuracy (%)",
                    title="A closer look at flip direction\n(each point is one fault test)")
        axes[1].legend(fontsize=8, loc="lower left")
        for axis in axes:
            axis.set_ylim(0, 103)
        figure.tight_layout()
        return figure

    def run_campaigns(self, campaigns: Sequence[FaultCampaign]) -> ResultTable:
        """Expand and evaluate a set of declarative single-fault campaigns."""
        campaign_list = tuple(campaigns)
        if not campaign_list:
            raise ValueError("provide at least one FaultExperiment")
        if any(not isinstance(campaign, FaultCampaign) for campaign in campaign_list):
            raise TypeError("every item must be a FaultExperiment")
        names = [campaign.name for campaign in campaign_list]
        if len(set(names)) != len(names):
            raise ValueError("experiment names must be unique")

        rows = []
        for campaign in campaign_list:
            for trial, fault_set in enumerate(
                build_single_trials(self._catalog, campaign), start=1
            ):
                flip = fault_set.flips[0]
                parameter = self._by_id[flip.parameter_id]
                candidate = self._make_candidate(parameter, flip.bit_index)
                evaluation = self.evaluate_faults(fault_set)
                rows.append(
                    {
                        "campaign": campaign.name,
                        "trial": trial,
                        **self._parameter_row(parameter),
                        "bit_index": flip.bit_index,
                        "fp32_field": candidate.fp32_field,
                        "bit_direction": candidate.bit_direction,
                        "selection": campaign.selection,
                        "clean_value": candidate.clean_value,
                        "faulted_value": candidate.faulted_value,
                        "accuracy": evaluation["accuracy"],
                        "relative_accuracy_drop": evaluation[
                            "relative_accuracy_drop"
                        ],
                        "rad": evaluation["relative_accuracy_drop"],
                        "predictions_changed": evaluation["predictions_changed"],
                        "_fault": flip,
                    }
                )
        return ResultTable(rows)

    def campaign_summary(self, results: ResultTable) -> ResultTable:
        """Summarise a single-fault result table by campaign name."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        rows = []
        for name in dict.fromkeys(results["campaign"]):
            selected = [row for row in results if row["campaign"] == name]
            accuracies = self._finite_column(selected, "accuracy")
            drops = self._finite_column(selected, "relative_accuracy_drop")
            rows.append(
                {
                    "campaign": name,
                    "trials": len(selected),
                    "mean_accuracy": statistics.fmean(accuracies),
                    "median_accuracy": statistics.median(accuracies),
                    "minimum_accuracy": min(accuracies),
                    "median_relative_drop": statistics.median(drops),
                    "maximum_relative_drop": max(drops),
                }
            )
        return ResultTable(rows)

    def show_campaign_summary(self, results: ResultTable) -> ResultTable:
        """Readable alias used by some instructor notebooks."""
        return self.campaign_summary(results)

    def plot_campaign_comparison(self, results: ResultTable):
        """Compare the faulty-accuracy distributions between campaigns."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        names = list(dict.fromkeys(results["campaign"]))
        if not names:
            raise ValueError("results are empty")
        values = [
            self._finite_column(
                (row for row in results if row["campaign"] == name), "accuracy"
            )
            for name in names
        ]
        plt = _pyplot()
        figure, axis = plt.subplots(figsize=(max(7, 1.6 * len(names)), 4.5))
        label_keyword = (
            {"tick_labels": names}
            if "tick_labels" in inspect.signature(axis.boxplot).parameters
            else {"labels": names}
        )
        axis.boxplot(values, showmeans=True, **label_keyword)
        axis.axhline(
            self.clean_accuracy,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"clean ({self.clean_accuracy:.1%})",
        )
        axis.set_ylabel("accuracy")
        axis.set_title("Single-fault campaign comparison")
        axis.tick_params(axis="x", rotation=25)
        axis.legend()
        figure.tight_layout()
        return figure

    def run_experiments(self, experiments: Sequence[FaultExperiment]) -> ResultTable:
        """Run every configured single-bit experiment."""
        return self.run_campaigns(experiments)

    def experiment_summary(self, results: ResultTable) -> ResultTable:
        """Show the settings actually tested alongside accuracy percentages."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        rows = []
        for name in dict.fromkeys(results["campaign"]):
            selected = [row for row in results if row["campaign"] == name]
            accuracy = self._finite_column(selected, "accuracy")

            def observed(field: str) -> str:
                values = sorted({str(row.get(field, "unknown")) for row in selected})
                return values[0] if len(values) == 1 else "mixed: " + ", ".join(values)

            rows.append({
                "experiment": name,
                "layer": observed("layer"),
                "parameter_type": observed("parameter_type"),
                "bit_positions": tuple(sorted({row["bit_index"] for row in selected
                                                if row.get("bit_index") is not None})),
                "bit_direction": observed("bit_direction"),
                "selection": observed("selection"),
                "trials": len(selected),
                "mean_accuracy_percent": 100 * statistics.fmean(accuracy) if accuracy else math.nan,
                "median_accuracy_percent": 100 * statistics.median(accuracy) if accuracy else math.nan,
                "minimum_accuracy_percent": 100 * min(accuracy) if accuracy else math.nan,
            })
        return ResultTable(rows)

    def plot_experiments(self, results: ResultTable):
        """Show each fault trial and the median accuracy of each experiment."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        names = list(dict.fromkeys(results["campaign"]))
        if not names:
            raise ValueError("results are empty")
        plt = _pyplot()
        figure, axis = plt.subplots(figsize=(max(7, 1.6 * len(names)), 4.5))
        tick_labels = []
        for position, name in enumerate(names):
            values = [100 * value for value in self._finite_column(
                (row for row in results if row["campaign"] == name), "accuracy")]
            tick_labels.append(f"{name}\n{len(values)} tests")
            if not values:
                continue
            xs = position + _numpy().linspace(-0.12, 0.12, len(values))
            axis.scatter(xs, values, alpha=0.7, color="tab:blue",
                         label="one fault trial" if position == 0 else None)
            axis.plot([position - 0.25, position + 0.25],
                      [statistics.median(values)] * 2, color="tab:orange", linewidth=2,
                      label="median accuracy" if position == 0 else None)
        axis.axhline(100 * self.clean_accuracy, color="black", linestyle="--", linewidth=1,
                     label=f"without faults ({self.clean_accuracy:.1%})")
        axis.set_xticks(range(len(names)), labels=tick_labels)
        axis.set_ylabel("Accuracy (%)")
        axis.set_title("Compare the single-bit experiments")
        axis.tick_params(axis="x", rotation=25)
        axis.legend()
        figure.tight_layout()
        return figure

    def target_oracle(
        self, target_class: int, query_limit: int = 20
    ) -> TargetOracle:
        """Create a fresh, query-limited local oracle."""
        return TargetOracle(self, target_class, query_limit)

    @staticmethod
    def _call_attack(
        attack: Callable[..., Any], oracle: TargetOracle, target_class: int
    ) -> Any:
        if not callable(attack):
            raise TypeError("attack must be callable")
        try:
            signature = inspect.signature(attack)
        except (TypeError, ValueError):
            return attack(oracle, target_class)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            parameter.kind == parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        )
        if has_varargs or len(positional) >= 2:
            return attack(oracle, target_class)
        return attack(oracle)

    def check_targeted_attack(
        self,
        attack: Callable[..., BitFlip | AttackCandidate],
        target_class: int,
        minimum_target_rate: float = 0.90,
        query_limit: int = 20,
    ) -> AttackResult:
        """Run a student's search and verify its returned concrete flip."""
        if not 0.0 <= minimum_target_rate <= 1.0:
            raise ValueError("minimum_target_rate must be between 0 and 1")
        oracle = self.target_oracle(target_class, query_limit)
        returned = self._call_attack(attack, oracle, target_class)
        flip = returned.flip if isinstance(returned, AttackCandidate) else returned
        if not isinstance(flip, BitFlip):
            raise TypeError("the attack must return a BitFlip or AttackCandidate")
        result = oracle.result_for(flip)
        if result is None:
            result = oracle.test(flip)
        if result.target_rate < minimum_target_rate:
            raise AssertionError(
                f"target rate {result.target_rate:.1%} is below the required "
                f"{minimum_target_rate:.1%}"
            )
        return result

    def plot_prediction_counts(self, result: AttackResult):
        """Compare clean predictions with the targeted-fault predictions."""
        if not isinstance(result, AttackResult):
            raise TypeError("result must be an AttackResult")
        np = _numpy()
        clean_counts = np.bincount(
            self._clean_predictions, minlength=self.class_count
        )
        positions = np.arange(self.class_count)
        width = 0.38
        plt = _pyplot()
        figure, axis = plt.subplots(figsize=(8, 4.2))
        axis.bar(positions - width / 2, clean_counts, width, label="clean")
        axis.bar(
            positions + width / 2,
            result.prediction_counts,
            width,
            label="faulty",
        )
        axis.axvline(result.target_class, color="tab:red", alpha=0.35)
        axis.set(
            xlabel="predicted class",
            ylabel="number of test examples",
            title=(
                f"Target class {result.target_class}: "
                f"{result.target_rate:.1%} of predictions"
            ),
            xticks=positions,
        )
        axis.legend()
        figure.tight_layout()
        return figure

    def _case_configs(self) -> tuple[dict[str, Any], ...]:
        cases = self.config.get("double_cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("lab_config.json has no double_cases")
        accepted_patterns = {"reinforcement", "non_monotonic", "recovery"}
        normalised = []
        names = set()
        for item in cases:
            if not isinstance(item, dict):
                raise ValueError("each double case must be an object")
            name = item.get("name")
            anchor = item.get("anchor")
            pattern = item.get("expected_pattern")
            if not isinstance(name, str) or not name:
                raise ValueError("every double case needs a name")
            if name in names:
                raise ValueError(f"duplicate double case: {name}")
            names.add(name)
            if pattern not in accepted_patterns:
                raise ValueError(
                    f"{name} expected_pattern must be one of "
                    f"{sorted(accepted_patterns)}"
                )
            if not isinstance(anchor, dict):
                raise ValueError(f"{name} has no anchor object")
            try:
                flip = BitFlip(anchor["parameter_id"], anchor["bit_index"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{name} has an invalid anchor") from error
            if flip.parameter_id not in self._by_id:
                raise ValueError(f"{name} anchor is absent from the model")
            normalised.append(dict(item))
        return tuple(normalised)

    def double_cases(self) -> ResultTable:
        """Show the supplied first fault and question for each two-fault case."""
        rows = []
        for case in self._case_configs():
            anchor = BitFlip(
                case["anchor"]["parameter_id"], case["anchor"]["bit_index"]
            )
            parameter = self._by_id[anchor.parameter_id]
            candidate = self._make_candidate(parameter, anchor.bit_index)
            evaluation = self.evaluate_faults([anchor])
            rows.append(
                {
                    "case": case["name"],
                    "expected_pattern": case["expected_pattern"],
                    "anchor_parameter_id": anchor.parameter_id,
                    "anchor_bit_index": anchor.bit_index,
                    "layer": parameter["layer"],
                    "parameter_type": parameter["tensor_kind"],
                    "fp32_field": candidate.fp32_field,
                    "bit_direction": candidate.bit_direction,
                    "clean_value": candidate.clean_value,
                    "anchor_faulted_value": candidate.faulted_value,
                    "anchor_accuracy": evaluation["accuracy"],
                    "question": case.get("question", ""),
                    "_anchor": anchor,
                }
            )
        return ResultTable(rows)

    def run_double_campaigns(
        self, campaigns: Sequence[DoubleFaultCampaign]
    ) -> ResultTable:
        """Evaluate fixed A, chosen B, and A+B from the same clean model."""
        campaign_list = tuple(campaigns)
        if not campaign_list:
            raise ValueError("provide at least one DoubleFaultExperiment")
        if any(
            not isinstance(campaign, DoubleFaultCampaign)
            for campaign in campaign_list
        ):
            raise TypeError("every item must be a DoubleFaultExperiment")
        by_name = {case["name"]: case for case in self._case_configs()}
        unknown = sorted({campaign.case for campaign in campaign_list} - set(by_name))
        if unknown:
            raise ValueError(f"unknown double-fault case(s): {', '.join(unknown)}")
        if len({campaign.case for campaign in campaign_list}) != len(campaign_list):
            raise ValueError("provide at most one experiment for each case")

        rows = []
        single_cache: dict[BitFlip, dict[str, Any]] = {}
        for campaign in campaign_list:
            case = by_name[campaign.case]
            anchor = BitFlip(
                case["anchor"]["parameter_id"], case["anchor"]["bit_index"]
            )
            anchor_parameter = self._by_id[anchor.parameter_id]
            anchor_candidate = self._make_candidate(
                anchor_parameter, anchor.bit_index
            )
            if anchor not in single_cache:
                single_cache[anchor] = self.evaluate_faults([anchor])
            anchor_result = single_cache[anchor]
            seconds = select_second_faults(self._catalog, anchor, campaign)
            for trial, second in enumerate(seconds, start=1):
                second_parameter = self._by_id[second.parameter_id]
                second_candidate = self._make_candidate(
                    second_parameter, second.bit_index
                )
                if second not in single_cache:
                    single_cache[second] = self.evaluate_faults([second])
                second_result = single_cache[second]
                combined_result = self.evaluate_faults([anchor, second])
                anchor_accuracy = anchor_result["accuracy"]
                second_accuracy = second_result["accuracy"]
                combined_accuracy = combined_result["accuracy"]
                rows.append(
                    {
                        "case": campaign.case,
                        "expected_pattern": case["expected_pattern"],
                        "trial": trial,
                        "anchor_parameter_id": anchor.parameter_id,
                        "anchor_bit_index": anchor.bit_index,
                        "anchor_clean_value": anchor_candidate.clean_value,
                        "anchor_faulted_value": anchor_candidate.faulted_value,
                        "anchor_accuracy": anchor_accuracy,
                        "second_parameter_id": second.parameter_id,
                        "second_bit_index": second.bit_index,
                        "second_fp32_field": second_candidate.fp32_field,
                        "second_bit_direction": second_candidate.bit_direction,
                        "second_clean_value": second_candidate.clean_value,
                        "second_faulted_value": second_candidate.faulted_value,
                        "second_accuracy": second_accuracy,
                        "combined_accuracy": combined_accuracy,
                        "reinforcement_score": (
                            min(anchor_accuracy, second_accuracy)
                            - combined_accuracy
                        ),
                        "non_monotonic_score": (
                            combined_accuracy - anchor_accuracy
                        ),
                        "distance_to_clean": abs(
                            self.clean_accuracy - combined_accuracy
                        ),
                        "_anchor": anchor,
                        "_second": second,
                    }
                )
        return ResultTable(rows)

    def run_double_experiments(
        self, experiments: Sequence[DoubleFaultExperiment]
    ) -> ResultTable:
        """Compare one fixed fault with each proposed second fault."""
        return self.run_double_campaigns(experiments)

    def plot_double_results(self, results: ResultTable):
        """Plot A, B, and A+B accuracy for each tested pair."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        cases = list(dict.fromkeys(results["case"]))
        if not cases:
            raise ValueError("results are empty")
        plt = _pyplot()
        figure, axes = plt.subplots(
            len(cases), 1, figsize=(9, max(3.2, 3.0 * len(cases))), squeeze=False
        )
        for axis, case in zip(axes[:, 0], cases):
            rows = sorted((row for row in results if row["case"] == case),
                          key=lambda row: row["second_bit_index"])
            x = [row["second_bit_index"] for row in rows]
            axis.plot(x, [100 * row["anchor_accuracy"] for row in rows], label="A")
            axis.scatter(
                x,
                [100 * row["second_accuracy"] for row in rows],
                s=18,
                alpha=0.7,
                label="B",
            )
            axis.scatter(
                x,
                [100 * row["combined_accuracy"] for row in rows],
                s=20,
                alpha=0.8,
                label="A+B",
            )
            axis.axhline(
                100 * self.clean_accuracy,
                color="black",
                linestyle="--",
                linewidth=1,
                label="without faults",
            )
            axis.set(
                xlabel="Bit position of fault B",
                ylabel="Accuracy (%)",
                title=case,
            )
            axis.legend(ncol=4, fontsize=8)
        figure.tight_layout()
        return figure

    def select_pair(
        self, results: ResultTable, case: str, objective: str
    ) -> dict[str, Any]:
        """Select the row that best demonstrates a requested interaction."""
        if not isinstance(results, ResultTable):
            raise TypeError("results must be a ResultTable")
        rows = [row for row in results if row.get("case") == case]
        if not rows:
            raise ValueError(f"results contain no rows for case {case!r}")
        aliases = {
            "reinforcement": "reinforcement",
            "non_monotonic": "non_monotonic",
            "non-monotonic": "non_monotonic",
            "largest-improvement": "non_monotonic",
            "recovery": "recovery",
            "closest-to-clean": "recovery",
        }
        if objective not in aliases:
            raise ValueError(
                "objective must be reinforcement, non_monotonic, recovery, "
                "largest-improvement, or closest-to-clean"
            )
        selected_objective = aliases[objective]
        if selected_objective == "reinforcement":
            return max(rows, key=lambda row: row["reinforcement_score"])
        if selected_objective == "non_monotonic":
            return max(rows, key=lambda row: row["non_monotonic_score"])
        return min(rows, key=lambda row: row["distance_to_clean"])

    def _arrays_with_flips(self, flips: Sequence[BitFlip]) -> dict[str, Any]:
        np = _numpy()
        normalised = self._normalise_flips(flips)
        arrays = {name: array.copy() for name, array in self._arrays.items()}
        grouped: dict[Any, list[int]] = {}
        for flip in normalised:
            if flip.parameter_id not in self._by_id:
                raise ValueError(f"unknown parameter_id: {flip.parameter_id}")
            grouped.setdefault(flip.parameter_id, []).append(flip.bit_index)
        for parameter_id, bit_indices in grouped.items():
            parameter = self._by_id[parameter_id]
            raw = struct.unpack(
                "<I", struct.pack("<f", float(parameter["value"]))
            )[0]
            for bit_index in bit_indices:
                raw ^= 1 << bit_index
            value = struct.unpack("<f", struct.pack("<I", raw))[0]
            if not math.isfinite(value):
                raise ValueError(f"{parameter_id} becomes non-finite")
            arrays[str(parameter["tensor"])][parameter["index"]] = np.float32(value)
        return arrays

    def plot_relu_trace(self, pair: Mapping[str, Any]):
        """Trace an affected hidden unit before and after its ReLU."""
        if not isinstance(pair, Mapping):
            raise TypeError("pair must be a row returned by select_pair")
        anchor = pair.get("_anchor")
        second = pair.get("_second")
        if not isinstance(anchor, BitFlip) or not isinstance(second, BitFlip):
            raise ValueError("pair does not contain the original fault objects")
        hidden_faults = [
            flip
            for flip in (anchor, second)
            if self._by_id[flip.parameter_id]["layer"] == HIDDEN
        ]
        if not hidden_faults:
            raise ValueError("a ReLU trace requires a pair affecting the hidden layer")
        unit = int(self._by_id[hidden_faults[0].parameter_id]["row"])
        states = {
            "clean": (),
            "A": (anchor,),
            "B": (second,),
            "A+B": (anchor, second),
        }
        traces = {}
        for name, faults in states.items():
            arrays = self._arrays if not faults else self._arrays_with_flips(faults)
            _, before, after = self._predict_with(arrays, include_hidden=True)
            traces[name] = (before[:, unit], after[:, unit])

        plt = _pyplot()
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for name, (before, after) in traces.items():
            axes[0].plot(before, ".", markersize=2, alpha=0.55, label=name)
            axes[1].plot(after, ".", markersize=2, alpha=0.55, label=name)
        axes[0].axhline(0.0, color="black", linewidth=1)
        axes[1].axhline(0.0, color="black", linewidth=1)
        axes[0].set(
            xlabel="test example",
            ylabel="activation",
            title=f"Hidden unit {unit}: before ReLU",
        )
        axes[1].set(
            xlabel="test example",
            ylabel="activation",
            title=f"Hidden unit {unit}: after ReLU",
        )
        axes[0].legend(markerscale=3)
        axes[1].legend(markerscale=3)
        figure.tight_layout()
        return figure

    def check_notebook(
        self,
        *,
        bit_sweep: BitSweepCampaign,
        follow_ups: Sequence[FaultCampaign],
        attack: Callable[..., BitFlip | AttackCandidate] | None = None,
        double_campaigns: Sequence[DoubleFaultCampaign] | None = None,
    ) -> dict[str, Any]:
        """Instructor checks; optional sections are checked only when supplied."""
        if not isinstance(bit_sweep, BitSweepCampaign):
            raise TypeError("bit_sweep must be a BitSweepCampaign")
        if set(bit_sweep.bit_positions) != set(ALL_BITS):
            raise AssertionError("the bit tests must cover all 32 bit positions")
        follow_up_list = tuple(follow_ups)
        if len(follow_up_list) < 2:
            raise AssertionError("define at least two follow-up experiments")

        follow_up_results = self.run_campaigns(follow_up_list)
        sweep_results = self.run_bit_sweep(bit_sweep)
        report = {
            "bit_sweep_rows": len(sweep_results),
            "follow_up_rows": len(follow_up_results),
            "status": "checks passed",
        }
        if attack is not None:
            target = self.config.get("target_challenge")
            if not isinstance(target, dict):
                raise ValueError("lab_config.json has no target_challenge")
            try:
                target_class = int(target["target_class"])
                query_limit = int(target["query_limit"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("target_challenge is invalid") from error
            attack_result = self.check_targeted_attack(
                attack, target_class=target_class,
                minimum_target_rate=0.90, query_limit=query_limit,
            )
            report.update(target_rate=attack_result.target_rate,
                          target_queries=attack_result.queries_used)
        if double_campaigns is not None:
            double_list = tuple(double_campaigns)
            expected_cases = {
                case["name"] for case in self._case_configs()
                if case["expected_pattern"] in {"non_monotonic", "recovery"}
            }
            tested_cases = {experiment.case for experiment in double_list}
            missing = sorted(expected_cases - tested_cases)
            if missing:
                raise AssertionError("missing double-fault case(s): " + ", ".join(missing))
            report["double_rows"] = len(self.run_double_campaigns(double_list))
        print("Notebook checks passed for the experiments provided.")
        return report


__all__ = [
    # Notebook interface
    "Lab",
    "ResultTable",
    "TargetOracle",
    "AttackCandidate",
    "AttackResult",
    # Campaign records
    "BitFlip",
    "FaultSet",
    "FaultSpec",
    "FaultCampaign",
    "BitSweepCampaign",
    "DoubleFaultCampaign",
    "BitExperiment",
    "FaultExperiment",
    "DoubleFaultExperiment",
    # Shared choices
    "ALL_BITS",
    "ANY",
    "SIGN",
    "EXPONENT",
    "MANTISSA",
    "ZERO_TO_ONE",
    "ONE_TO_ZERO",
    "HIDDEN",
    "OUTPUT",
    "WEIGHT",
    "BIAS",
    "POSITIVE",
    "NEGATIVE",
    "ZERO",
    "RANDOM",
    "BALANCED",
    "LARGEST_CHANGE",
    "LARGEST_MAGNITUDE",
    "ALL",
    "SAME_PARAMETER_DIFFERENT_BIT",
    "SAME_LAYER_DIFFERENT_PARAMETER",
    "DIFFERENT_PARAMETER",
    "DIFFERENT_LAYER",
]
