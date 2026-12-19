import importlib
import threading

from .hidden_sync import make_signal, notify, wait


# Each helper module is first imported (and executed) by `loader`, then
# imported again by `user` through `sys.modules` after it is fully loaded.
def loader(done):
    from . import imported_settings_a  # noqa: F401
    from . import imported_settings_b  # noqa: F401
    from . import imported_settings_c  # noqa: F401

    notify(done)


def user(done):
    wait(done)
    from .imported_settings_a import SETTINGS

    _ = SETTINGS["mode"]
    module = importlib.import_module(".imported_settings_b", __package__)
    _ = module.SETTINGS["mode"]
    from . import imported_settings_c

    _ = imported_settings_c.SETTINGS["mode"]


def concurrent_loader(barrier, name):
    barrier.wait()
    importlib.import_module(name)


def main():
    done = make_signal()
    threads = [
        threading.Thread(target=loader, args=(done,)),
        threading.Thread(target=user, args=(done,)),
    ]
    # Concurrent first imports of different modules share
    # `importlib._bootstrap._module_locks` under the global import lock.
    barrier = threading.Barrier(2)
    threads += [
        threading.Thread(target=concurrent_loader, args=(barrier, name))
        for name in ("json", "csv")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
