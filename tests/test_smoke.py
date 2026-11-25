"""Stage 2 smoke: package import only. Real CA/GA tests start in Stage 4+."""

from fireguard import __version__


def test_package_imports():
    assert __version__ == "0.1.0"
