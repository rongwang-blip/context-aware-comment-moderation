"""Dynamic batching: comments from concurrent requests are scored together, up to `max_batch` or `max_wait_ms`, which
is where a GPU's throughput comes from."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Generic, TypeVar

from modcascade.classifier.tier import FastScores, FastTierProtocol
from modcascade.common.contract import ModerationRequest

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class MicroBatcher(Generic[T, R]):
    """Feeds items to a blocking `fn(list[T]) -> list[R]` in batches, on one worker thread."""

    def __init__(self, fn: Callable[[list[T]], list[R]], max_batch: int = 32, max_wait_ms: float = 5.0):
        self.fn = fn
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000
        self._queue: asyncio.Queue[tuple[T, asyncio.Future[R]]] = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batcher")
        self._worker: asyncio.Task | None = None

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="micro-batcher")

    async def stop(self) -> None:
        if self._worker:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
            self._worker = None
        while not self._queue.empty():
            _, future = self._queue.get_nowait()
            if not future.done():
                future.set_exception(RuntimeError("The batcher stopped"))
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def submit_many(self, items: Sequence[T]) -> list[R]:
        if self._worker is None:
            raise RuntimeError("The batcher isn't running")
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in items]
        for item, future in zip(items, futures, strict=True):
            self._queue.put_nowait((item, future))
        return list(await asyncio.gather(*futures))

    async def _collect(self) -> list[tuple[T, asyncio.Future[R]]]:
        batch = [await self._queue.get()]
        deadline = asyncio.get_running_loop().time() + self.max_wait
        while len(batch) < self.max_batch:
            if not self._queue.empty():
                batch.append(self._queue.get_nowait())
                continue
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            # Callers that gave up (e.g. a client disconnected) don't need their item scored
            live = [(item, future) for item, future in batch if not future.done()]
            if not live:
                continue
            try:
                results = await loop.run_in_executor(self._executor, self.fn, [item for item, _ in live])
                if len(results) != len(live):
                    raise RuntimeError(f"Batch function returned {len(results)} results for {len(live)} items")
            except Exception as error:  # noqa: BLE001 -- handed to every caller in the batch
                logger.exception("A batch of %d failed", len(live))
                for _, future in live:
                    if not future.done():
                        future.set_exception(error)
                continue
            for (_, future), result in zip(live, results, strict=True):
                if not future.done():
                    future.set_result(result)


class BatchingFastScorer:
    """The pipeline's fast scorer in the service: every request's comments go through one shared batcher."""

    def __init__(self, tier: FastTierProtocol, max_batch: int, max_wait_ms: float):
        self.tier = tier
        self.batcher: MicroBatcher[ModerationRequest, FastScores] = MicroBatcher(tier.score, max_batch, max_wait_ms)

    @property
    def versions(self) -> dict[str, str]:
        return self.tier.versions

    async def score(self, requests: Sequence[ModerationRequest]) -> list[FastScores]:
        return await self.batcher.submit_many(requests)
