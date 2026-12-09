import json

from app import vault_unseal


def test_unseal_uses_recovery_only_when_needed(tmp_path, monkeypatch):
    path = tmp_path / "recovery.json"
    path.write_text(json.dumps({"keys_base64": ["test-key"]}), encoding="utf-8")
    calls = []
    def fake_request(url, body=None):
        calls.append((url, body))
        return {"initialized": True, "sealed": body is None}
    monkeypatch.setattr(vault_unseal, "request", fake_request)
    assert vault_unseal.ensure_unsealed("http://vault", str(path)) == "unsealed"
    assert calls[1][1] == {"key": "test-key"}
