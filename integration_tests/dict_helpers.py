import threading


def run_together(*funcs):
    """Run each function in its own thread, unordered with the others."""
    barrier = threading.Barrier(len(funcs))

    def run(func):
        barrier.wait()
        func()

    threads = [threading.Thread(target=run, args=(func,)) for func in funcs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
