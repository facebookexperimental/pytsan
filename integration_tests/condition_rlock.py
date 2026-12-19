import threading

from .hidden_sync import make_signal, notify, wait


class Protected(dict):
    pass


# Writes made before `wait()` must be visible to the next owner of the lock,
# which acquires it after `wait()` releases it through `_release_save()`.
def requester(cond, data, waiting):
    with cond:
        data["request"] = 1
        notify(waiting)
        cond.wait()


def responder(cond, data, waiting):
    wait(waiting)
    with cond:
        _ = data["request"]
        cond.notify()


# Writes made after `notify()` but before releasing the lock must be visible to
# the waiter, which reacquires the lock through `_acquire_restore()`.
def waiter(cond, data, waiting):
    with cond:
        notify(waiting)
        cond.wait()
        _ = data["response"]


def notifier(cond, data, waiting):
    wait(waiting)
    with cond:
        cond.notify()
        data["response"] = 1


def run_pair(first, second):
    cond = threading.Condition()
    data = Protected()
    waiting = make_signal()
    threads = [
        threading.Thread(target=fn, args=(cond, data, waiting))
        for fn in (first, second)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    run_pair(requester, responder)
    run_pair(waiter, notifier)


if __name__ == "__main__":
    main()
