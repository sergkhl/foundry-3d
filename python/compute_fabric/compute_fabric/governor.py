"""2-Lane 16 GB M2 Pro RAM Governor for ComputeFabric (ADR 0003).

Lane 1 (Lane1CpuPool):
  Always-warm SIMD CPU lane (< 400 MiB budget) for lam-int8.onnx (2-thread CPU EP,
  NEVER CoreML EP), toktx/Meshopt jobs, and iPhone UDP 21412 bridge.

Lane 2 (Lane2ExclusiveMetal):
  Strict asyncio.Semaphore(1) exclusive semaphore for heavy Apple Metal / Blender
  workloads (google/gnm GMR ~3.6 GB, Cycles GI, headless WebGPU QA) with automatic
  idle eviction (default 300 s, configurable for fast unit testing).
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

from compute_fabric.config import ComputeFabricConfig, validate_onnx_providers

T = TypeVar("T")
EvictCallback = Callable[[str], Awaitable[None] | None]


class LaneBudgetExceededError(RuntimeError):
    """Raised when a Lane 1 workload would exceed the configured MiB RAM budget."""


@dataclass(frozen=True, slots=True)
class Lane1Lease:
    """Active memory lease inside Lane 1."""

    lease_id: str
    job_name: str
    estimated_mib: float
    acquired_at: float


@dataclass(frozen=True, slots=True)
class Lane2Lease:
    """Active exclusive Metal/Blender lease inside Lane 2."""

    model_name: str
    estimated_mib: float
    acquired_at: float


class Lane1CpuPool:
    """Always-warm SIMD CPU lane with strict MiB budget enforcement."""

    def __init__(
        self,
        *,
        max_budget_mib: float = 400.0,
        lam_threads: int = 2,
        allowed_onnx_providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        if max_budget_mib <= 0:
            raise ValueError(f"max_budget_mib must be > 0, got {max_budget_mib!r}")
        if lam_threads < 1:
            raise ValueError(f"lam_threads must be >= 1, got {lam_threads!r}")

        self.max_budget_mib = float(max_budget_mib)
        self.lam_threads = int(lam_threads)
        self.allowed_onnx_providers = validate_onnx_providers(
            allowed_onnx_providers,
            cpu_only=True,
        )

        self._lock = threading.Lock()
        self._residents: dict[str, float] = {}
        self._active_jobs: dict[str, tuple[str, float]] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max(2, self.lam_threads),
            thread_name_prefix="compute-fabric-lane1",
        )
        self._closed = False

    @property
    def used_mib(self) -> float:
        with self._lock:
            resident_mib = sum(self._residents.values())
            active_mib = sum(mib for _, mib in self._active_jobs.values())
            return round(resident_mib + active_mib, 3)

    @property
    def available_mib(self) -> float:
        return round(max(0.0, self.max_budget_mib - self.used_mib), 3)

    @property
    def residents(self) -> dict[str, float]:
        with self._lock:
            return dict(self._residents)

    @property
    def active_jobs(self) -> list[str]:
        with self._lock:
            return [name for name, _ in self._active_jobs.values()]

    def register_resident(self, name: str, mib: float) -> None:
        """Reserve memory for an always-warm Lane 1 resident (e.g. lam-int8.onnx)."""
        if mib < 0:
            raise ValueError(f"Resident MiB must be >= 0, got {mib!r}")
        with self._lock:
            existing = self._residents.get(name, 0.0)
            current = sum(self._residents.values()) + sum(m for _, m in self._active_jobs.values())
            projected = current - existing + float(mib)
            if projected > self.max_budget_mib:
                raise LaneBudgetExceededError(
                    f"Lane 1 resident {name!r} ({mib:.1f} MiB) exceeds budget "
                    f"({projected:.1f} > {self.max_budget_mib:.1f} MiB)."
                )
            self._residents[name] = float(mib)

    def unregister_resident(self, name: str) -> None:
        """Release a warm Lane 1 resident memory reservation."""
        with self._lock:
            self._residents.pop(name, None)

    def _reserve_job(self, job_name: str, estimated_mib: float) -> Lane1Lease:
        if estimated_mib < 0:
            raise ValueError(f"estimated_mib must be >= 0, got {estimated_mib!r}")
        with self._lock:
            current = sum(self._residents.values()) + sum(m for _, m in self._active_jobs.values())
            projected = current + float(estimated_mib)
            if projected > self.max_budget_mib:
                raise LaneBudgetExceededError(
                    f"Lane 1 job {job_name!r} ({estimated_mib:.1f} MiB) exceeds budget "
                    f"({projected:.1f} > {self.max_budget_mib:.1f} MiB)."
                )
            lease_id = uuid.uuid4().hex
            self._active_jobs[lease_id] = (job_name, float(estimated_mib))
            return Lane1Lease(
                lease_id=lease_id,
                job_name=job_name,
                estimated_mib=float(estimated_mib),
                acquired_at=time.monotonic(),
            )

    def _release_job(self, lease_id: str) -> None:
        with self._lock:
            self._active_jobs.pop(lease_id, None)

    @asynccontextmanager
    async def acquire(
        self,
        job_name: str,
        estimated_mib: float = 0.0,
    ) -> AsyncIterator[Lane1Lease]:
        """Acquire a temporary MiB reservation on Lane 1."""
        lease = self._reserve_job(job_name, estimated_mib)
        try:
            yield lease
        finally:
            self._release_job(lease.lease_id)

    async def run_cpu(
        self,
        fn: Callable[..., T],
        *args: Any,
        job_name: str = "cpu_job",
        estimated_mib: float = 0.0,
        **kwargs: Any,
    ) -> T:
        """Run a blocking SIMD CPU workload inside Lane 1's bounded thread pool."""
        async with self.acquire(job_name, estimated_mib=estimated_mib):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def status(self) -> dict[str, Any]:
        """Return Lane 1 telemetry snapshot."""
        return {
            "budgetMiB": self.max_budget_mib,
            "usedMiB": self.used_mib,
            "availableMiB": self.available_mib,
            "lamThreads": self.lam_threads,
            "residents": self.residents,
            "activeJobs": self.active_jobs,
            "allowedProviders": list(self.allowed_onnx_providers),
        }

    def shutdown(self) -> None:
        """Shutdown Lane 1's worker thread pool."""
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=False, cancel_futures=True)


class Lane2ExclusiveMetal:
    """Exclusive Metal/Blender semaphore (= 1) with automatic idle model eviction."""

    def __init__(
        self,
        *,
        idle_evict_sec: float = 300.0,
        on_evict: EvictCallback | None = None,
    ) -> None:
        if idle_evict_sec <= 0:
            raise ValueError(f"idle_evict_sec must be > 0, got {idle_evict_sec!r}")
        self.idle_evict_sec = float(idle_evict_sec)
        self._global_on_evict = on_evict

        self._semaphore = asyncio.Semaphore(1)
        self._busy = False
        self._active_job: str | None = None
        self._loaded_model: str | None = None
        self._loaded_mib: float = 0.0
        self._model_evict_callback: EvictCallback | None = None
        self._generation = 0
        self._evict_task: asyncio.Task[None] | None = None
        self._eviction_count = 0
        self._last_released_at: float | None = None

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def active_job(self) -> str | None:
        return self._active_job

    @property
    def loaded_model(self) -> str | None:
        return self._loaded_model

    @property
    def loaded_mib(self) -> float:
        return self._loaded_mib

    @property
    def eviction_count(self) -> int:
        return self._eviction_count

    def _cancel_evict_timer(self) -> None:
        if self._evict_task is not None and not self._evict_task.done():
            self._evict_task.cancel()
        self._evict_task = None

    async def _invoke_evict_callback(self, callback: EvictCallback | None, model_name: str) -> None:
        if callback is None:
            return
        result = callback(model_name)
        if inspect.isawaitable(result):
            await result

    async def _evict_loaded_locked(self) -> str | None:
        model = self._loaded_model
        if model is None:
            return None
        model_cb = self._model_evict_callback
        self._loaded_model = None
        self._loaded_mib = 0.0
        self._model_evict_callback = None
        self._eviction_count += 1

        await self._invoke_evict_callback(model_cb, model)
        await self._invoke_evict_callback(self._global_on_evict, model)
        return model

    async def _idle_evict_worker(self, expected_generation: int) -> None:
        try:
            await asyncio.sleep(self.idle_evict_sec)
        except asyncio.CancelledError:
            return

        async with self._semaphore:
            if (
                self._busy
                or self._generation != expected_generation
                or self._loaded_model is None
            ):
                return
            await self._evict_loaded_locked()

    @asynccontextmanager
    async def acquire(
        self,
        model_name: str,
        *,
        estimated_mib: float = 0.0,
        on_evict: EvictCallback | None = None,
    ) -> AsyncIterator[Lane2Lease]:
        """Acquire exclusive Lane 2 Metal/Blender access and manage model residency."""
        await self._semaphore.acquire()
        try:
            self._cancel_evict_timer()
            self._generation += 1

            if self._loaded_model is not None and self._loaded_model != model_name:
                await self._evict_loaded_locked()

            self._busy = True
            self._active_job = model_name
            self._loaded_model = model_name
            self._loaded_mib = float(estimated_mib)
            if on_evict is not None:
                self._model_evict_callback = on_evict

            lease = Lane2Lease(
                model_name=model_name,
                estimated_mib=float(estimated_mib),
                acquired_at=time.monotonic(),
            )
            yield lease
        finally:
            self._busy = False
            self._active_job = None
            self._last_released_at = time.monotonic()
            self._generation += 1
            release_generation = self._generation
            if self._loaded_model is not None:
                self._evict_task = asyncio.create_task(
                    self._idle_evict_worker(release_generation),
                    name=f"lane2-idle-evict-{self._loaded_model}",
                )
            self._semaphore.release()

    async def evict_now(self) -> str | None:
        """Immediately evict the currently resident Lane 2 model once idle."""
        async with self._semaphore:
            self._cancel_evict_timer()
            self._generation += 1
            return await self._evict_loaded_locked()

    async def shutdown(self) -> None:
        """Cancel idle timers and release any loaded Lane 2 model."""
        self._cancel_evict_timer()
        if not self._busy and self._loaded_model is not None:
            await self.evict_now()

    def status(self) -> dict[str, Any]:
        """Return Lane 2 telemetry snapshot."""
        return {
            "busy": self._busy,
            "activeJob": self._active_job,
            "loadedModel": self._loaded_model,
            "loadedMiB": self._loaded_mib,
            "idleEvictSec": self.idle_evict_sec,
            "evictionCount": self._eviction_count,
        }


class ComputeGovernor:
    """Unified 2-lane RAM governor coordinating Lane 1 CPU and Lane 2 Metal."""

    def __init__(
        self,
        config: ComputeFabricConfig,
        *,
        on_lane2_evict: EvictCallback | None = None,
    ) -> None:
        self.config = config
        self.lane1 = Lane1CpuPool(
            max_budget_mib=config.max_lane1_mib,
            lam_threads=config.lam_threads,
            allowed_onnx_providers=config.allowed_onnx_providers,
        )
        self.lane2 = Lane2ExclusiveMetal(
            idle_evict_sec=config.lane2_idle_evict_sec,
            on_evict=on_lane2_evict,
        )

    def status(self) -> dict[str, Any]:
        return {
            "lane1": self.lane1.status(),
            "lane2": self.lane2.status(),
        }

    async def shutdown(self) -> None:
        await self.lane2.shutdown()
        self.lane1.shutdown()
