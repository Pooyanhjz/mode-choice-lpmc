from mode_choice_lpmc.data import sha256_of

def test_sha256_of(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_bytes(b"abc")

    result = sha256_of(file)

    assert result == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
