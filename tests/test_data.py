import pytest
from mode_choice_lpmc.data import sha256_of, download_lpmc, load_lpmc


def test_sha256_of(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_bytes(b"abc")

    result = sha256_of(file)

    assert result == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_download_lpmc(tmp_path):
    # Create a local source file
    source = tmp_path / "source.dat"
    source.write_bytes(b"abc")

    # Define the destination
    dest = tmp_path / "out" / "lpmc.dat"

    # Download and verify
    result = download_lpmc(
        dest,
        url=source.as_uri(),
        expected_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )

    assert result == dest
    assert result.exists()
    assert result.read_bytes() == b"abc"


def test_download_lpmc_wrong_checksum(tmp_path):
    # Create a local source file
    source = tmp_path / "source.dat"
    source.write_bytes(b"abc")

    # Define the destination
    dest = tmp_path / "out" / "lpmc.dat"

    # Expect a ValueError because the checksum is incorrect
    with pytest.raises(ValueError):
        download_lpmc(
            dest,
            url=source.as_uri(),
            expected_sha256="0" * 64
        )

    # Verify that neither the destination nor the temporary file exists
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_download_lpmc_skips_when_valid(tmp_path):
    # Create an already downloaded file
    dest = tmp_path / "lpmc.dat"
    dest.write_bytes(b"abc")

    # Define a URL pointing to a nonexistent file
    missing = tmp_path / "missing.dat"

    # Call download_lpmc
    result = download_lpmc(
        dest,
        url=missing.as_uri(),
        expected_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )

    # Verify that the existing valid file was reused
    assert result == dest
    assert dest.read_bytes() == b"abc"

def test_load_lpmc(tmp_path):
    file = tmp_path / "sample.dat"

    file.write_text(
        "trip_id\thousehold_id\ttravel_mode\n"
        "0\t0\t4\n"
        "1\t0\t3\n"
    )

    df = load_lpmc(file)

    assert df.shape == (2, 3)
    assert list(df.columns) == ["trip_id", "household_id", "travel_mode"]

def test_load_lpmc_missing_file(tmp_path):
    missing = tmp_path / "missing.dat"

    with pytest.raises(FileNotFoundError):
        load_lpmc(missing)