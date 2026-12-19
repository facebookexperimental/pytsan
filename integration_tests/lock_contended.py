import threading
import time

from .hidden_sync import make_signal, notify, wait


class Protected(dict):
    pass


def reader(lock, data, about_to_acquire):
    notify(about_to_acquire)
    with lock:
        return data["value"]


def main():
    lock = threading.Lock()
    data = Protected()
    about_to_acquire = make_signal()
    lock.acquire()
    t = threading.Thread(target=reader, args=(lock, data, about_to_acquire))
    t.start()
    wait(about_to_acquire)
    # Let the reader block in acquire() before the protected write.
    time.sleep(0.1)
    data["value"] = 1
    lock.release()
    t.join()


if __name__ == "__main__":
    main()
