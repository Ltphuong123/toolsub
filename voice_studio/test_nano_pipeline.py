import asyncio
import unittest

from nano_trial.pipeline import ordered_slots


async def collect(iterator):
    return [item async for item in iterator]


class NanoPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_replaces_short_partner_before_first_finishes_and_preserves_order(self):
        replacement_started = asyncio.Event()
        started = []
        active = maximum = 0
        first_finished = False
        replacement_overlapped = False

        async def generate(value):
            nonlocal active, maximum, first_finished, replacement_overlapped
            started.append(value)
            active += 1
            maximum = max(maximum, active)
            try:
                if value == 0:
                    await replacement_started.wait()
                    first_finished = True
                elif value == 2:
                    replacement_overlapped = not first_finished
                    replacement_started.set()
                else:
                    await asyncio.sleep(0)
                return f"audio-{value}"
            finally:
                active -= 1

        results = await asyncio.wait_for(collect(ordered_slots(range(12), generate)), 2)
        self.assertTrue(replacement_overlapped)
        self.assertEqual(results, [(i, f"audio-{i}") for i in range(12)])
        self.assertEqual(started, list(range(12)))
        self.assertEqual(maximum, 2)
        self.assertEqual(active, 0)

    async def test_reorder_window_limits_work_while_earliest_item_is_blocked(self):
        release_first, window_finished = asyncio.Event(), asyncio.Event()
        started = []

        async def generate(value):
            started.append(value)
            if value == 0:
                await release_first.wait()
            if value == 3:
                window_finished.set()
            return value

        stream = ordered_slots(range(20), generate, window=4)
        first = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(window_finished.wait(), 2)
            await asyncio.sleep(0)
            self.assertEqual(started, [0, 1, 2, 3])
            release_first.set()
            results = [await asyncio.wait_for(first, 2)]
            results.extend(await asyncio.wait_for(collect(stream), 2))
            self.assertEqual(results, list(enumerate(range(20))))
        finally:
            if not first.done():
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            await stream.aclose()

    async def test_error_cancels_and_joins_other_active_call(self):
        first_started = asyncio.Event()
        tasks, cancelled = [], []

        async def generate(value):
            tasks.append(asyncio.current_task())
            if value == 0:
                first_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.append(value)
            await first_started.wait()
            raise RuntimeError("failed cue")

        with self.assertRaisesRegex(RuntimeError, "failed cue"):
            await asyncio.wait_for(collect(ordered_slots(range(10), generate)), 2)
        self.assertEqual(cancelled, [0])
        self.assertEqual(len(tasks), 2)
        self.assertTrue(all(task.done() for task in tasks))

    async def test_consumer_cancellation_joins_both_calls(self):
        both_started = asyncio.Event()
        tasks, stopped = [], []

        async def generate(value):
            tasks.append(asyncio.current_task())
            if len(tasks) == 2:
                both_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(value)

        consumer = asyncio.create_task(collect(ordered_slots(range(10), generate)))
        await asyncio.wait_for(both_started.wait(), 2)
        consumer.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await consumer
        self.assertEqual(sorted(stopped), [0, 1])
        self.assertTrue(all(task.done() for task in tasks))

    async def test_explicit_close_joins_prefetched_calls(self):
        replacement_started = asyncio.Event()
        tasks, stopped = [], []

        async def generate(value):
            tasks.append(asyncio.current_task())
            if value == 0:
                return value
            if value == 2:
                replacement_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(value)

        stream = ordered_slots(range(10), generate)
        self.assertEqual(await asyncio.wait_for(anext(stream), 2), (0, 0))
        await asyncio.wait_for(replacement_started.wait(), 2)
        await stream.aclose()
        self.assertEqual(sorted(stopped), [1, 2])
        self.assertTrue(all(task.done() for task in tasks))

    async def test_empty_input_and_invalid_windows_do_not_generate(self):
        async def generate(value):
            self.fail("No calls should be made")

        self.assertEqual(await collect(ordered_slots([], generate)), [])
        for window in (0, 1, -1, 2.5):
            with self.subTest(window=window), self.assertRaises(ValueError):
                await collect(ordered_slots([1], generate, window=window))

    async def test_three_and_four_slots_refill_before_first_finishes_in_order(self):
        for slots in (3, 4):
            with self.subTest(slots=slots):
                replacement_started = asyncio.Event()
                active = maximum = 0
                tasks = []

                async def generate(value):
                    nonlocal active, maximum
                    tasks.append(asyncio.current_task())
                    active += 1
                    maximum = max(maximum, active)
                    try:
                        if value == 0:
                            await replacement_started.wait()
                        elif value == slots:
                            replacement_started.set()
                        else:
                            await asyncio.sleep(0)
                        return f"audio-{value}"
                    finally:
                        active -= 1

                results = await asyncio.wait_for(
                    collect(ordered_slots(range(20), generate, max_concurrent=slots)), 2
                )
                self.assertEqual(results, [(i, f"audio-{i}") for i in range(20)])
                self.assertEqual(maximum, slots)
                self.assertEqual(active, 0)
                self.assertTrue(all(task.done() for task in tasks))

    async def test_general_reorder_window_bounds_default_and_custom_prefetch(self):
        for slots, requested_window in ((3, None), (4, None), (3, 3), (4, 5)):
            window = requested_window or 2 * slots
            with self.subTest(slots=slots, window=requested_window):
                release_first, window_finished = asyncio.Event(), asyncio.Event()
                started = []

                async def generate(value):
                    started.append(value)
                    if value == 0:
                        await release_first.wait()
                    if value == window - 1:
                        window_finished.set()
                    return value

                stream = ordered_slots(
                    range(20), generate, max_concurrent=slots, window=requested_window
                )
                first = asyncio.create_task(anext(stream))
                try:
                    await asyncio.wait_for(window_finished.wait(), 2)
                    await asyncio.sleep(0)
                    self.assertEqual(started, list(range(window)))
                    release_first.set()
                    results = [await asyncio.wait_for(first, 2)]
                    results.extend(await asyncio.wait_for(collect(stream), 2))
                    self.assertEqual(results, list(enumerate(range(20))))
                finally:
                    if not first.done():
                        first.cancel()
                        await asyncio.gather(first, return_exceptions=True)
                    await stream.aclose()

    async def test_general_cancellation_joins_all_three_or_four_active_calls(self):
        for slots in (3, 4):
            with self.subTest(slots=slots):
                all_started = asyncio.Event()
                tasks, stopped = [], []

                async def generate(value):
                    tasks.append(asyncio.current_task())
                    if len(tasks) == slots:
                        all_started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.append(value)

                consumer = asyncio.create_task(
                    collect(ordered_slots(range(20), generate, max_concurrent=slots))
                )
                await asyncio.wait_for(all_started.wait(), 2)
                consumer.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await consumer
                self.assertEqual(sorted(stopped), list(range(slots)))
                self.assertTrue(all(task.done() for task in tasks))

    async def test_general_close_joins_all_prefetched_calls(self):
        for slots in (3, 4):
            with self.subTest(slots=slots):
                replacement_started = asyncio.Event()
                tasks, stopped = [], []

                async def generate(value):
                    tasks.append(asyncio.current_task())
                    if value == 0:
                        return value
                    if value == slots:
                        replacement_started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.append(value)

                stream = ordered_slots(range(20), generate, max_concurrent=slots)
                self.assertEqual(await asyncio.wait_for(anext(stream), 2), (0, 0))
                await asyncio.wait_for(replacement_started.wait(), 2)
                await stream.aclose()
                self.assertEqual(sorted(stopped), list(range(1, slots + 1)))
                self.assertTrue(all(task.done() for task in tasks))

    async def test_general_single_slot_empty_input_and_invalid_limits(self):
        async def generate(value):
            return value

        self.assertEqual(
            await collect(ordered_slots(range(5), generate, max_concurrent=1)),
            list(enumerate(range(5))),
        )
        self.assertEqual(await collect(ordered_slots([], generate, max_concurrent=4)), [])
        for slots in (0, -1, 5, 2.5, True, "3"):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                await collect(ordered_slots([1], generate, max_concurrent=slots))
        for window in (0, 1, 3, 4.5, True, "8"):
            with self.subTest(window=window), self.assertRaises(ValueError):
                await collect(ordered_slots([1], generate, max_concurrent=4, window=window))


if __name__ == "__main__":
    unittest.main()
