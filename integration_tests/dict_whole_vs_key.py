from .dict_helpers import run_together


def whole_reads(d):
    for _ in d:
        pass
    _ = len(d)
    _ = d == {}


def key_reads(d):
    _ = d["a"]
    d.get("b")


def iterate(d):
    for _ in d:
        pass


def iterate_items(d):
    for _ in d.items():
        pass


def insert(d):
    d["new"] = 1


def pop(d):
    d.pop("a")


def clear(d):
    d.clear()


def get(d):
    d.get("a")


def length(d):
    return len(d)


def compare(d):
    return d == {"a": 1}


def delete(d):
    del d["a"]


def update(d):
    d.update({"b": 2})


def read(d):
    return d["a"]


def main():
    phases = [
        (iterate, insert),
        (iterate_items, pop),
        (clear, get),
        (length, insert),
        (compare, delete),
        (update, read),
        # Last, so that the check file's trailing CHECK-NOT covers only it.
        (whole_reads, key_reads),
    ]
    for whole, key in phases:
        d = {"a": 1, "b": 2}
        run_together(lambda: whole(d), lambda: key(d))


MIN_PYTHON = (3, 14)


if __name__ == "__main__":
    main()
