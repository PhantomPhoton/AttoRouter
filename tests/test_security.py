from attorouter.security import hash_key, verify_key


def test_hash_and_verify():
    stored = hash_key("hunter2-hunter2")
    assert stored.startswith("sha256:") and len(stored) == 7 + 64
    assert verify_key("hunter2-hunter2", stored)
    assert not verify_key("hunter3-hunter3", stored)


def test_verify_plaintext_stored():
    assert verify_key("plain-secret", "plain-secret")
    assert not verify_key("plain-secret", "other-secret")
    assert not verify_key(hash_key("plain-secret"), "plain-secret")
