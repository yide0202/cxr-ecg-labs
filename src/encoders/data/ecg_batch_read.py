"""Bounded concurrent file I/O; yields in the original requested order."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque

def ordered_prefetch(function, indices, workers=4, prefetch=16):
    iterator=iter(indices)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=deque()
        for _ in range(prefetch):
            try: i=next(iterator)
            except StopIteration: break
            pending.append((i,pool.submit(function,i)))
        while pending:
            i,future=pending.popleft()
            yield i,future.result()
            try: j=next(iterator)
            except StopIteration: continue
            pending.append((j,pool.submit(function,j)))
