import threading

from .hidden_sync import make_signal, notify, wait


class Shared(dict):
    pass


def holder(lock, data, held, probed):
    with lock:
        data["value"] = 1
    lock.acquire()
    notify(held)
    wait(probed)
    lock.release()


def prober(lock, data, held, probed):
    wait(held)
    if not lock.acquire(blocking=False):
        _ = data["value"]
    notify(probed)


def main():
    lock = threading.Lock()
    data = Shared()
    held = make_signal()
    probed = make_signal()
    threads = [
        threading.Thread(target=fn, args=(lock, data, held, probed))
        for fn in (holder, prober)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
