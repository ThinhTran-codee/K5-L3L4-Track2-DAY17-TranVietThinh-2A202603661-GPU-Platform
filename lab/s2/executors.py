"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    given, but it does NOT work yet on Windows/macOS (or with spawn). Find out why.
    run_async        TODO (IO work only: use the async variant of W3)
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def _apply_task(item):
    fn, task = item
    return fn(*task)


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as ex:
        return list(ex.map(_apply_task, [(fn, t) for t in tasks]))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(n)

    async def _bounded(t):
        async with sem:
            return await afn(*t)

    return list(await asyncio.gather(*(_bounded(t) for t in tasks)))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
