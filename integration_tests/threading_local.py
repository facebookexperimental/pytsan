import threading


class State(threading.local):
    pass


def use(local, barrier, value):
    barrier.wait()
    local.value = value
    _ = local.value


def main():
    for local in (threading.local(), State()):
        barrier = threading.Barrier(2)
        threads = [
            threading.Thread(target=use, args=(local, barrier, value))
            for value in range(barrier.parties)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


MIN_PYTHON = (3, 14)


if __name__ == "__main__":
    main()
