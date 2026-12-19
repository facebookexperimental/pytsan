from .dict_helpers import run_together


def write(d):
    d["shared"] = 1


def read(d):
    return d.get("shared")


def main():
    d = {}
    run_together(lambda: write(d), lambda: write(d))
    d = {}
    run_together(lambda: read(d), lambda: write(d))


MIN_PYTHON = (3, 14)


if __name__ == "__main__":
    main()
