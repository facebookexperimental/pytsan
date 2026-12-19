from .dict_helpers import run_together


class Key:
    """A key hashed by Python code, so it is tracked on the whole dict."""

    def __init__(self, n):
        self.n = n

    def __hash__(self):
        return hash(self.n)

    def __eq__(self, other):
        return isinstance(other, Key) and self.n == other.n


def store(d, *keys):
    for key in keys:
        d[key] = 1


def store_42(d):
    d[42] = 1


def store_type(d):
    d[int] = 1


def store_one(d, one):
    d[one] = 1


def store_custom(d, key):
    d[key] = 1


def main():
    d = {}
    run_together(lambda: store_42(d), lambda: store_42(d))
    d = {}
    run_together(lambda: store_type(d), lambda: store_type(d))
    # Equal keys of different types are the same entry.
    d = {}
    run_together(lambda: store_one(d, 1), lambda: store_one(d, True))
    d = {}
    run_together(lambda: store_custom(d, Key(1)), lambda: store_custom(d, Key(2)))
    # Last, so that the check file's trailing CHECK-NOT covers only these.
    d = {}
    run_together(
        lambda: store(d, 1, 2**100, 1.5, None, object()),
        lambda: store(d, 2, 2**100 + 1, 2.5, b"bytes", object()),
    )


MIN_PYTHON = (3, 14)


if __name__ == "__main__":
    main()
