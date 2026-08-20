from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "extract_hazard_features.py"
SPEC = importlib.util.spec_from_file_location("extract_hazard_features", MODULE_PATH)
assert SPEC and SPEC.loader
extract_hazard_features = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extract_hazard_features)


def test_negative_source_allocation_is_deterministic_and_covers_every_split() -> None:
    items = [{"member_name": f"negative-{index}.jpg"} for index in range(10)]

    first = extract_hazard_features.allocate_items_to_splits(items, seed=42)
    second = extract_hazard_features.allocate_items_to_splits(items, seed=42)

    assert first == second
    assert {split: len(samples) for split, samples in first.items()} == {
        "train": 6,
        "valid": 2,
        "test": 2,
    }
    assigned_names = [sample["member_name"] for samples in first.values() for sample in samples]
    assert len(assigned_names) == len(set(assigned_names)) == len(items)


def test_pre_extraction_verification_rejects_a_missing_label() -> None:
    with pytest.raises(RuntimeError, match="valid: non_hazardous=0"):
        extract_hazard_features.verify_source_split_allocation(
            {"train": 1, "valid": 1, "test": 1},
            {"negative": {"train": 1, "valid": 0, "test": 1}},
        )


def test_hazardous_inference_is_sent_in_bounded_batches() -> None:
    class FakePredictor:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], int | None]] = []

        def load_model(self) -> object:
            return object()

        def _infer(self, _model: object, source: list[str], batch_size: int | None = None) -> list[object]:
            self.calls.append((source, batch_size))
            return [object() for _ in source]

        def _result_to_detections(self, _result: object, **_kwargs: object) -> list[object]:
            return []

    predictor = FakePredictor()
    rows = extract_hazard_features.build_rows_for_images(
        "train",
        [Path(f"image-{index}.jpg") for index in range(5)],
        predictor,
        analyzer=object(),
        label_name="hazardous",
        batch_size=2,
    )

    assert rows == []
    assert [len(source) for source, _ in predictor.calls] == [2, 2, 1]
    assert all(batch_size == 2 for _, batch_size in predictor.calls)
