"""Leakage guards: patients stay together, and an existing split is never redrawn."""
import numpy as np
import pandas as pd
import pytest

from scripts.register_dataset import register_one
from src.data.manifest import MANIFEST_COLUMNS
from src.data.registry import DatasetSpec
from src.train.splits import add_split


def _rows(prefix, n, patient_ids=None):
    return pd.DataFrame({
        "image_path": [f"{prefix}{i}" for i in range(n)],
        "grade": [i % 5 for i in range(n)],
        "quality": -1,
        "source": prefix,
        "patient_id": np.nan if patient_ids is None else patient_ids,
        "eye": np.nan,
        "visit": np.nan,
    })[MANIFEST_COLUMNS]


def _split(df, path):
    df.to_csv(path, index=False)
    return add_split(path)


def test_mixed_manifest_keeps_patients_together_and_other_rows_stable(tmp_path):
    no_ids = _rows("aptos", 200)
    with_ids = _rows("eyepacs", 200, [f"p{i // 2}" for i in range(200)])
    mixed = _split(pd.concat([no_ids, with_ids]), tmp_path / "mixed.csv")

    assert len(mixed) == 400
    eyepacs = mixed[mixed["source"] == "eyepacs"]
    assert (eyepacs.groupby("patient_id")["split"].nunique() == 1).all()
    # adding a dataset must not move images of the one already there
    alone = _split(no_ids, tmp_path / "alone.csv").set_index("image_path")["split"]
    together = mixed[mixed["source"] == "aptos"].set_index("image_path")["split"]
    assert together.to_dict() == alone.to_dict()


def test_resplitting_keeps_the_existing_split(tmp_path):
    path = tmp_path / "m.csv"
    first = _split(_rows("aptos", 200), path).set_index("image_path")["split"]
    second = add_split(path).set_index("image_path")["split"]
    assert second.to_dict() == first.to_dict()


def _register(tmp_path, images, **kwargs):
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"image": images, "level": 0}).to_csv(labels, index=False)
    spec = DatasetSpec(name="ds", root="r", labels=str(labels),
                       image_col="image", grade_col="level", **kwargs)
    return register_one(spec, tmp_path)


def test_register_extracts_patient_id_from_image_name(tmp_path):
    df = _register(tmp_path, ["10_left", "10_right", "13_left"],
                   patient_id_col="image", patient_id_pattern=r"^(\d+)_")
    assert df["patient_id"].tolist() == ["10", "10", "13"]


def test_register_rejects_unusable_patient_id_config(tmp_path):
    with pytest.raises(ValueError, match="patient_id_pattern"):
        _register(tmp_path, ["nope"], patient_id_col="image", patient_id_pattern=r"^(\d+)_")
    with pytest.raises(ValueError, match="patient"):
        _register(tmp_path, ["10_left"], patient_id_col="patient")
