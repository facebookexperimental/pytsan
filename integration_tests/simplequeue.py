import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor


class Protected(dict):
    pass


def consumer(q):
    for _ in range(2):
        message = q.get()
        _ = message["value"]


def producer(q):
    message = Protected()
    message["value"] = 1
    q.put(message)


def direct():
    q = queue.SimpleQueue()
    threads = [threading.Thread(target=consumer, args=(q,))]
    threads += [threading.Thread(target=producer, args=(q,)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def read(data):
    return data["value"]


def executor():
    data = Protected()
    with ThreadPoolExecutor(max_workers=1) as pool:
        # Start the worker so the next task is handed over through the queue
        # rather than by starting a thread, then let it go idle in `get()` so
        # that its idle-semaphore bookkeeping does not order it after main.
        pool.submit(lambda: None).result()
        time.sleep(0.1)
        data["value"] = 1
        pool.submit(read, data).result()


def main():
    direct()
    executor()


if __name__ == "__main__":
    main()
