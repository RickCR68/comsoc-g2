import wnv


class TestPackage:
    def test_imports_and_has_a_version(self):
        assert isinstance(wnv.__version__, str)
