from __future__ import annotations

import pickle

import numpy as np

from amr_robustness.data import (
    DEFAULT_SYNTHETIC_MODULATIONS,
    dataset_statistics,
    format_dataset_statistics,
    generate_synthetic_iq_dataset,
    load_radioml2016a,
    split_dataset,
    stratified_train_val_test_split,
)


def test_generate_synthetic_iq_dataset_shapes_labels_and_snrs() -> None:
    dataset = generate_synthetic_iq_dataset(
        samples_per_combination=2,
        sample_length=64,
        snrs=(-4, 8),
        seed=7,
    )

    expected_examples = len(DEFAULT_SYNTHETIC_MODULATIONS) * 2 * 2
    assert dataset.samples.shape == (expected_examples, 2, 64)
    assert tuple(dataset.label_names) == DEFAULT_SYNTHETIC_MODULATIONS
    assert set(dataset.labels.tolist()) == set(range(len(DEFAULT_SYNTHETIC_MODULATIONS)))
    assert set(dataset.snrs.tolist()) == {-4, 8}

    stats = dataset_statistics(dataset)
    assert stats["num_examples"] == expected_examples
    assert stats["class_counts"]["BPSK"] == 4
    assert stats["snr_counts"][-4] == expected_examples // 2


def test_load_radioml2016a_from_mock_pickle(tmp_path) -> None:
    payload = {
        (b"BPSK", -2): np.ones((3, 2, 16), dtype=np.float32),
        ("QPSK", 4): np.full((2, 16, 2), 2.0, dtype=np.float32),
    }
    dataset_path = tmp_path / "RML2016.10a_dict.pkl"
    with dataset_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=2)

    dataset = load_radioml2016a(dataset_path)

    assert dataset.samples.shape == (5, 2, 16)
    assert dataset.label_names == ("BPSK", "QPSK")
    assert dataset.labels.tolist() == [0, 0, 0, 1, 1]
    assert dataset.snrs.tolist() == [-2, -2, -2, 4, 4]
    np.testing.assert_allclose(dataset.samples[:3], 1.0)
    np.testing.assert_allclose(dataset.samples[3:], 2.0)
    assert len(dataset) == 5


def test_stratified_split_indices_are_non_empty_and_cover_dataset() -> None:
    dataset = generate_synthetic_iq_dataset(
        samples_per_combination=4,
        sample_length=32,
        snrs=(-6, 0, 6),
        seed=11,
    )

    indices = stratified_train_val_test_split(
        dataset.labels,
        dataset.snrs,
        train_size=0.5,
        val_size=0.25,
        test_size=0.25,
        seed=19,
    )

    assert len(indices.train) > 0
    assert len(indices.val) > 0
    assert len(indices.test) > 0

    combined = np.concatenate([indices.train, indices.val, indices.test])
    assert np.array_equal(np.unique(combined), np.arange(dataset.num_examples))


def test_split_dataset_preserves_all_classes_in_each_split_when_data_is_sufficient() -> None:
    dataset = generate_synthetic_iq_dataset(
        samples_per_combination=4,
        sample_length=48,
        snrs=(-8, 0, 8),
        seed=23,
    )

    splits = split_dataset(
        dataset,
        train_size=0.5,
        val_size=0.25,
        test_size=0.25,
        seed=29,
    )

    full_label_set = set(range(dataset.num_classes))
    for subset in (splits.train, splits.val, splits.test):
        assert subset.num_examples > 0
        assert set(subset.labels.tolist()) == full_label_set
        assert set(subset.snrs.tolist()) == {-8, 0, 8}


def test_format_dataset_statistics_includes_label_snr_breakdown() -> None:
    dataset = generate_synthetic_iq_dataset(
        samples_per_combination=1,
        sample_length=16,
        snrs=(0,),
        modulations=("BPSK", "QPSK"),
        seed=3,
    )

    rendered = format_dataset_statistics(dataset_statistics(dataset))

    assert "source: synthetic" in rendered
    assert "examples: 2" in rendered
    assert "label_snr_counts:" in rendered
    assert "BPSK@0" in rendered
