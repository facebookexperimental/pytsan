import _thread
import threading
import time

from .hidden_sync import make_signal, notify, wait


class Protected(dict):
    pass


def read_then_write(data):
    _ = data["before_start"]
    data["before_join"] = 1


def joinable_thread():
    data = Protected()
    data["before_start"] = 1
    handle = _thread.start_joinable_thread(lambda: read_then_write(data))
    handle.join()
    _ = data["before_join"]


def threading_thread_join():
    data = Protected()
    data["before_start"] = 1
    t = threading.Thread(target=read_then_write, args=(data,))
    t.start()
    t.join()
    _ = data["before_join"]


def threading_thread_is_alive():
    data = Protected()
    data["before_start"] = 1
    t = threading.Thread(target=read_then_write, args=(data,))
    t.start()
    while t.is_alive():
        time.sleep(0.01)
    _ = data["before_join"]


def new_thread():
    data = Protected()
    data["before_start"] = 1
    done = make_signal()

    def run():
        _ = data["before_start"]
        notify(done)

    _thread.start_new_thread(run, ())
    wait(done)


def main():
    joinable_thread()
    threading_thread_join()
    threading_thread_is_alive()
    new_thread()


if __name__ == "__main__":
    main()
