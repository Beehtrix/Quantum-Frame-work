"""Regression tests: ``qai info`` must read real ``.qmodel`` files."""

import subprocess
import sys

import qai


def _run_info(path, *extra):
    return subprocess.run(
        [sys.executable, "-m", "qai", "info", str(path), *extra],
        capture_output=True,
        text=True,
    )


def _trained_classifier():
    X, y = qai.load_iris()
    model = qai.build(technique="classifier")
    model.train(X, y)
    return model


def test_qai_info_refuses_pickle_without_consent(tmp_path):
    model = _trained_classifier()
    path = tmp_path / "model.qmodel"
    model.save(str(path))

    result = _run_info(path)

    assert result.returncode != 0
    assert "allow-pickle" in result.stderr


def test_qai_info_reads_model_saved_by_model_save_with_consent(tmp_path):
    model = _trained_classifier()
    path = tmp_path / "model.qmodel"
    model.save(str(path))

    result = _run_info(path, "--allow-pickle")

    assert result.returncode == 0, result.stderr
    assert "technique: classifier" in result.stdout


def test_qai_models_list_skips_pickle_without_consent(tmp_path):
    model = _trained_classifier()
    path = tmp_path / "model.qmodel"
    model.save(str(path))

    result = subprocess.run(
        [sys.executable, "-m", "qai", "models", "list", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "model.qmodel" not in result.stdout

    trusted = subprocess.run(
        [sys.executable, "-m", "qai", "models", "list", "--allow-pickle", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert trusted.returncode == 0, trusted.stderr
    assert "model.qmodel" in trusted.stdout


def test_qai_info_reads_zip_bundle(tmp_path):
    model = _trained_classifier()
    path = tmp_path / "bundle.qmodel"
    qai.save_bundle(model, str(path))

    result = _run_info(path)

    assert result.returncode == 0, result.stderr
    assert "technique: classifier" in result.stdout
