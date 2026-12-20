"""The language model and its calibration: pLM-109Mf is the default, its calibration is the one fitted for it, and a
weights file that is not the model's is refused."""
import pytest

from skuld import models


def test_default_is_plm_109mf():
    assert models.DEFAULT == 'pLM-109Mf'
    assert models.get().name == 'pLM-109Mf'
    assert list(models.MODELS) == ['pLM-109Mf']


def test_calibration_is_the_models_own():
    m = models.get()
    assert models.sha256(models.DATA / m.calibration_file) == m.calibration_sha256
    cal = models.calibration(m)
    assert len(cal) == 30
    assert sum(1 for k in cal if k[0] == 'beyondband') == 15


def test_other_weights_refused(tmp_path):
    f = tmp_path / 'other.pt'
    f.write_bytes(b'not the weights')
    with pytest.raises(ValueError, match = 'is not the weights of pLM-109Mf'):
        models.check_weights(models.get(), f)


def test_unknown_model_refused():
    with pytest.raises(ValueError, match = 'unknown language model'):
        models.get('pLM-109M')


def test_weights_address_fixed():
    """pLM-109Mf's weights are downloaded from the release that first published them, v0.1.0, whatever the version of
    Skuld (a point release must not look for them under its own version)."""
    assert models.get().weights_url == 'https://github.com/tnn111/Skuld/releases/download/v0.1.0/pLM-109Mf.pt'
