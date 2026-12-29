"""Taslak deposu: kaydet → listele → yükle → sil; geçersiz kimlik klasör dışına çıkamaz."""
from types import SimpleNamespace

import numpy as np
import pytest

from appcore.domain.entities import DocumentInput
from appcore.errors import InputError
from appcore.infrastructure.drafts import DraftRepository


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("AI515_DRAFTS_DIR", raising=False)
    return DraftRepository(SimpleNamespace(root=tmp_path, data_root=tmp_path, in_space=False))


def test_kaydet_yukle_sil(repo):
    rng = np.random.default_rng(0)
    img, auth = (rng.integers(0, 256, (20, 30, 3), np.uint8) for _ in range(2))
    mask = np.zeros((20, 30), np.uint8); mask[4:9, 5:12] = 255
    steps = [{"cat": "k", "name": "n", "params": [1.0, 2.0, 3.0], "mode": "m"}]
    did, meta, folder = repo.save("Çağ fişi", DocumentInput(img, mask, auth), steps, "testing:1", "test")
    assert did.endswith("_Cag_fisi") and folder.is_dir() and meta["steps"] == steps
    assert [i for _, i in repo.list()] == [did]
    doc, m = repo.load(did)
    assert np.array_equal(doc.image, img) and np.array_equal(doc.mask, mask) and np.array_equal(doc.authentic, auth)
    assert m["steps"] == steps and m["sample_key"] == "testing:1"
    repo.delete(did)
    assert repo.list() == [] and not folder.exists()


@pytest.mark.parametrize("bad", [None, "", "..", "../x", "a/b", "a\\b"])
def test_gecersiz_kimlik(repo, bad):
    for f in (repo.load, repo.delete):
        with pytest.raises(InputError):
            f(bad)
