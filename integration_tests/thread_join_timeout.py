import threading

from .hidden_sync import make_signal, notify, wait


class Shared(dict):
    pass


def writer(data, written, release):
    data["value"] = 1
    notify(written)
    wait(release)


def main():
    data = Shared()
    written = make_signal()
    release = make_signal()
    t = threading.Thread(target=writer, args=(data, written, release))
    t.start()
    wait(written)
    # The thread is still running, so a timed-out join does not order its write.
    t.join(timeout=0.01)
    _ = data["value"]
    notify(release)
    t.join()


if __name__ == "__main__":
    main()
