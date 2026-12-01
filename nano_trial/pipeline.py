"""Bounded continuous scheduling independent of the Nano/GPU runtime."""
from __future__ import annotations

import asyncio


async def ordered_slots(items, generate, max_concurrent=2, window=None):
    """Yield ``(index, await generate(item))`` in input order.

    Keep up to ``max_concurrent`` calls active, replacing each finished call
    without waiting for the other calls. The reorder window bounds active calls
    plus buffered results when an early item is slow. Closing or cancelling the
    iterator cancels and joins its remaining calls before returning control.
    """
    if type(max_concurrent) is not int or not 1 <= max_concurrent <= 4:
        raise ValueError("Concurrency must be an integer between 1 and 4.")
    if window is None:
        window = 2 * max_concurrent
    if type(window) is not int or window < max_concurrent:
        raise ValueError("The scheduling window must be an integer at least as large as concurrency.")

    source = iter(items)
    running = {}
    completed = {}
    next_submit = next_yield = 0
    exhausted = False

    async def invoke(item):
        return await generate(item)

    def fill_slots():
        nonlocal next_submit, exhausted
        while not exhausted and len(running) < max_concurrent and next_submit < next_yield + window:
            try:
                item = next(source)
            except StopIteration:
                exhausted = True
                break
            task = asyncio.create_task(invoke(item))
            running[task] = next_submit
            next_submit += 1

    try:
        fill_slots()
        while running or completed:
            if next_yield in completed:
                result = completed.pop(next_yield)
                index = next_yield
                next_yield += 1
                fill_slots()
                yield index, result
                continue

            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                index = running.pop(task)
                # Observe errors immediately, including a later item failing
                # while an earlier item is still running.
                completed[index] = task.result()
            fill_slots()
    finally:
        remaining = list(running)
        for task in remaining:
            task.cancel()
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)

