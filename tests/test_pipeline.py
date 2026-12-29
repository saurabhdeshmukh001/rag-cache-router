import hashlib
import numpy as np
import pytest

from app import config
from app.cache import SemanticCache, normalize
from app.pipeline import Pipeline


def fake_embed(text):
    v = np.zeros(64)
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    return (v / np.linalg.norm(v)).tolist()


def fake_llm(answer="Yes [account.md]"):
    def complete(model, system, user):
        return {"text": answer, "input_tokens": 1000, "output_tokens": 100}
    return complete


def make(tmp_path, complete=None):
    (tmp_path / "account.md").write_text("Reset your password from the sign-in page.")
    return Pipeline(fake_embed, complete or fake_llm(), str(tmp_path), str(tmp_path / "r.db"), None)


def test_repeat_hits_cache_and_is_free(tmp_path):
    p = make(tmp_path)
    assert not p.answer("reset password")["cache_hit"]
    assert p.answer("Reset password?")["cache_hit"]
    assert p.log.db.execute("select cost from requests order by id desc").fetchone()[0] == 0


def test_tenant_personal_and_version_isolation(tmp_path):
    p = make(tmp_path)
    p.answer("reset password", tenant="a")
    assert not p.answer("reset password", tenant="b")["cache_hit"]
    assert not p.answer("reset password", tenant="a", personal=True)["cache_hit"]
    p.corpus.version = "changed"
    assert not p.answer("reset password", tenant="a")["cache_hit"]


def test_different_numbers_miss():
    c = SemanticCache(64)
    v = fake_embed("limit for plan")
    c.store(v, "limit for plan 1", "x", [], "v", "t")
    assert c.lookup(v, "limit for plan 2", "v", "t", 0.9)[0] is None


def test_escalation_counts_both_calls_and_skips_cache(tmp_path):
    p = make(tmp_path, fake_llm("I don't know."))
    p.answer("reset password")
    cost, escalated = p.log.db.execute("select cost, escalated from requests").fetchone()
    small, large = config.PRICES[config.SMALL_MODEL], config.PRICES[config.LARGE_MODEL]
    expected = sum(1000 * i + 100 * o for i, o in (small, large)) / 1e6
    assert escalated == 1 and cost == pytest.approx(expected)
    assert not p.answer("reset password")["cache_hit"]


def test_errors_are_logged(tmp_path):
    def boom(*_):
        raise RuntimeError("api down")
    p = make(tmp_path, boom)
    with pytest.raises(RuntimeError):
        p.answer("reset password")
    assert "api down" in p.log.db.execute("select error from requests").fetchone()[0]


def test_normalize_keeps_versions():
    assert normalize("What's new in v2.5?") == "what s new in v2.5"
