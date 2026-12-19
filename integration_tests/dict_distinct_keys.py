from .dict_helpers import run_together

COUNTER_A = 0
COUNTER_B = 0


def use_key(d, key):
    d[key] = 1
    _ = d[key]
    _ = key in d
    d.get(key)
    d.setdefault(key, 2)
    d[key] += 1
    del d[key]
    d[key] = 3
    d.pop(key)


def bump_a():
    global COUNTER_A
    COUNTER_A = COUNTER_A + 1


def bump_b():
    global COUNTER_B
    COUNTER_B = COUNTER_B + 1


def main():
    shared = {"existing": 0}
    # Built at runtime, so neither key is interned.
    a, b = (f"key-{i}" for i in range(2))
    run_together(lambda: use_key(shared, a), lambda: use_key(shared, b))
    run_together(lambda: use_key(shared, 1), lambda: use_key(shared, 2))
    run_together(lambda: use_key(shared, ("a", 1)), lambda: use_key(shared, ("b", 1)))
    run_together(bump_a, bump_b)


MIN_PYTHON = (3, 14)


if __name__ == "__main__":
    main()
