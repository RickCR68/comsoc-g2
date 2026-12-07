import wnv


def test_package_imports_and_has_a_version():
    assert isinstance(wnv.__version__, str)
