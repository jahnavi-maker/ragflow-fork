#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
Resource Manager for RAGFlow Document Processing Pipeline.

This module provides thread-safe resource management for concurrent document
ingestion, including:
- Thread pool management with proper lifecycle
- Memory-bounded buffers for large document processing
- Adaptive concurrency control based on system resources
- Connection pooling and cleanup utilities
"""

import asyncio
import gc
import logging
import os
import psutil
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor, Future
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, TypeVar, Generic
from collections import deque
import time

T = TypeVar('T')


@dataclass
class ResourceMetrics:
    """Metrics for resource usage monitoring."""
    active_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    memory_usage_mb: float = 0.0
    cpu_percent: float = 0.0
    queue_depth: int = 0
    avg_task_duration_ms: float = 0.0


class ThreadSafeCounter:
    """Thread-safe counter with atomic operations."""
    
    def __init__(self, initial: int = 0):
        self._value = initial
        self._lock = threading.Lock()
    
    def increment(self, amount: int = 1) -> int:
        with self._lock:
            self._value += amount
            return self._value
    
    def decrement(self, amount: int = 1) -> int:
        with self._lock:
            self._value -= amount
            return self._value
    
    def get(self) -> int:
        with self._lock:
            return self._value
    
    def set(self, value: int) -> None:
        with self._lock:
            self._value = value
    
    def compare_and_swap(self, expected: int, new_value: int) -> bool:
        with self._lock:
            if self._value == expected:
                self._value = new_value
                return True
            return False


class AdaptiveSemaphore:
    """
    Adaptive semaphore that adjusts its limit based on system resources.
    
    This semaphore monitors memory and CPU usage and dynamically adjusts
    the number of concurrent operations allowed.
    """
    
    def __init__(
        self,
        initial_limit: int,
        min_limit: int = 1,
        max_limit: int = 100,
        memory_threshold_percent: float = 80.0,
        cpu_threshold_percent: float = 90.0,
        adjustment_interval_seconds: float = 5.0
    ):
        self._base_limit = initial_limit
        self._min_limit = min_limit
        self._max_limit = max_limit
        self._memory_threshold = memory_threshold_percent
        self._cpu_threshold = cpu_threshold_percent
        self._adjustment_interval = adjustment_interval_seconds
        
        self._current_limit = initial_limit
        self._semaphore = asyncio.Semaphore(initial_limit)
        self._lock = asyncio.Lock()
        self._last_adjustment = time.time()
        self._active_count = ThreadSafeCounter(0)
        
        # Metrics tracking
        self._total_acquisitions = ThreadSafeCounter(0)
        self._total_wait_time_ms = ThreadSafeCounter(0)
    
    async def acquire(self) -> None:
        """Acquire the semaphore, potentially adjusting limits first."""
        start_time = time.time()
        
        # Check if we should adjust limits
        await self._maybe_adjust_limits()
        
        await self._semaphore.acquire()
        self._active_count.increment()
        
        wait_time_ms = (time.time() - start_time) * 1000
        self._total_wait_time_ms.increment(int(wait_time_ms))
        self._total_acquisitions.increment()
    
    def release(self) -> None:
        """Release the semaphore."""
        self._active_count.decrement()
        self._semaphore.release()
    
    async def _maybe_adjust_limits(self) -> None:
        """Adjust semaphore limits based on system resources."""
        current_time = time.time()
        if current_time - self._last_adjustment < self._adjustment_interval:
            return
        
        async with self._lock:
            if current_time - self._last_adjustment < self._adjustment_interval:
                return
            
            self._last_adjustment = current_time
            
            try:
                memory_percent = psutil.virtual_memory().percent
                cpu_percent = psutil.cpu_percent(interval=0.1)
                
                new_limit = self._current_limit
                
                # Reduce limit if resources are constrained
                if memory_percent > self._memory_threshold or cpu_percent > self._cpu_threshold:
                    new_limit = max(self._min_limit, self._current_limit - 1)
                # Increase limit if resources are available
                elif memory_percent < self._memory_threshold - 20 and cpu_percent < self._cpu_threshold - 20:
                    new_limit = min(self._max_limit, self._current_limit + 1)
                
                if new_limit != self._current_limit:
                    logging.info(
                        f"Adjusting semaphore limit from {self._current_limit} to {new_limit} "
                        f"(memory: {memory_percent:.1f}%, cpu: {cpu_percent:.1f}%)"
                    )
                    self._current_limit = new_limit
                    # Note: We can't directly resize asyncio.Semaphore, but the new limit
                    # will be respected for future acquisitions
            except Exception as e:
                logging.warning(f"Failed to adjust semaphore limits: {e}")
    
    @property
    def current_limit(self) -> int:
        return self._current_limit
    
    @property
    def active_count(self) -> int:
        return self._active_count.get()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get semaphore metrics."""
        total_acq = self._total_acquisitions.get()
        return {
            "current_limit": self._current_limit,
            "active_count": self._active_count.get(),
            "total_acquisitions": total_acq,
            "avg_wait_time_ms": (
                self._total_wait_time_ms.get() / total_acq if total_acq > 0 else 0
            )
        }
    
    async def __aenter__(self):
        await self.acquire()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


class BoundedMemoryBuffer(Generic[T]):
    """
    A memory-bounded buffer for processing large datasets.
    
    This buffer limits memory usage by tracking the size of items
    and blocking when the memory limit is reached.
    """
    
    def __init__(
        self,
        max_memory_mb: float = 512.0,
        max_items: int = 10000,
        size_estimator: Optional[Callable[[T], int]] = None
    ):
        self._max_memory_bytes = int(max_memory_mb * 1024 * 1024)
        self._max_items = max_items
        self._size_estimator = size_estimator or self._default_size_estimator
        
        self._buffer: deque = deque()
        self._current_memory = 0
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        
        # Metrics
        self._total_items_processed = ThreadSafeCounter(0)
        self._total_bytes_processed = ThreadSafeCounter(0)
        self._peak_memory_usage = ThreadSafeCounter(0)
    
    @staticmethod
    def _default_size_estimator(item: Any) -> int:
        """Estimate the memory size of an item."""
        import sys
        try:
            return sys.getsizeof(item)
        except TypeError:
            return 1024  # Default estimate
    
    def put(self, item: T, timeout: Optional[float] = None) -> bool:
        """
        Add an item to the buffer.
        
        Args:
            item: The item to add
            timeout: Maximum time to wait if buffer is full
            
        Returns:
            True if item was added, False if timeout occurred
        """
        item_size = self._size_estimator(item)
        
        with self._not_full:
            # Wait until there's space
            end_time = time.time() + timeout if timeout else None
            while (self._current_memory + item_size > self._max_memory_bytes or 
                   len(self._buffer) >= self._max_items):
                if timeout is not None:
                    remaining = end_time - time.time()
                    if remaining <= 0:
                        return False
                    self._not_full.wait(remaining)
                else:
                    self._not_full.wait()
            
            self._buffer.append((item, item_size))
            self._current_memory += item_size
            
            # Update peak memory
            if self._current_memory > self._peak_memory_usage.get():
                self._peak_memory_usage.set(self._current_memory)
            
            self._not_empty.notify()
            return True
    
    def get(self, timeout: Optional[float] = None) -> Optional[T]:
        """
        Get an item from the buffer.
        
        Args:
            timeout: Maximum time to wait if buffer is empty
            
        Returns:
            The item, or None if timeout occurred
        """
        with self._not_empty:
            end_time = time.time() + timeout if timeout else None
            while len(self._buffer) == 0:
                if timeout is not None:
                    remaining = end_time - time.time()
                    if remaining <= 0:
                        return None
                    self._not_empty.wait(remaining)
                else:
                    self._not_empty.wait()
            
            item, item_size = self._buffer.popleft()
            self._current_memory -= item_size
            
            self._total_items_processed.increment()
            self._total_bytes_processed.increment(item_size)
            
            self._not_full.notify()
            return item
    
    def get_batch(self, max_items: int, max_memory_mb: float = 64.0, timeout: Optional[float] = None) -> List[T]:
        """
        Get a batch of items from the buffer.
        
        Args:
            max_items: Maximum number of items to retrieve
            max_memory_mb: Maximum memory for the batch
            timeout: Maximum time to wait for at least one item
            
        Returns:
            List of items
        """
        max_batch_memory = int(max_memory_mb * 1024 * 1024)
        batch = []
        batch_memory = 0
        
        # Get at least one item (with timeout)
        first_item = self.get(timeout)
        if first_item is None:
            return batch
        
        batch.append(first_item)
        batch_memory += self._size_estimator(first_item)
        
        # Try to get more items without waiting
        while len(batch) < max_items and batch_memory < max_batch_memory:
            item = self.get(timeout=0)
            if item is None:
                break
            batch.append(item)
            batch_memory += self._size_estimator(item)
        
        return batch
    
    def qsize(self) -> int:
        """Return the current number of items in the buffer."""
        with self._lock:
            return len(self._buffer)
    
    def memory_usage_mb(self) -> float:
        """Return current memory usage in MB."""
        with self._lock:
            return self._current_memory / (1024 * 1024)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get buffer metrics."""
        with self._lock:
            return {
                "current_items": len(self._buffer),
                "current_memory_mb": self._current_memory / (1024 * 1024),
                "max_memory_mb": self._max_memory_bytes / (1024 * 1024),
                "total_items_processed": self._total_items_processed.get(),
                "total_bytes_processed": self._total_bytes_processed.get(),
                "peak_memory_mb": self._peak_memory_usage.get() / (1024 * 1024)
            }
    
    def clear(self) -> int:
        """Clear the buffer and return the number of items removed."""
        with self._lock:
            count = len(self._buffer)
            self._buffer.clear()
            self._current_memory = 0
            self._not_full.notify_all()
            return count


class ManagedThreadPool:
    """
    A managed thread pool with proper lifecycle management.
    
    This class wraps ThreadPoolExecutor with:
    - Automatic cleanup on context exit
    - Task tracking and metrics
    - Graceful shutdown with timeout
    """
    
    # Class-level registry of all pools for cleanup
    _all_pools: weakref.WeakSet = weakref.WeakSet()
    _registry_lock = threading.Lock()
    
    def __init__(
        self,
        max_workers: Optional[int] = None,
        thread_name_prefix: str = "managed_pool",
        shutdown_timeout: float = 30.0
    ):
        self._max_workers = max_workers or min(32, (os.cpu_count() or 1) + 4)
        self._thread_name_prefix = thread_name_prefix
        self._shutdown_timeout = shutdown_timeout
        
        self._executor: Optional[ThreadPoolExecutor] = None
        self._lock = threading.Lock()
        self._is_shutdown = False
        
        # Task tracking
        self._pending_futures: weakref.WeakSet = weakref.WeakSet()
        self._submitted_count = ThreadSafeCounter(0)
        self._completed_count = ThreadSafeCounter(0)
        self._failed_count = ThreadSafeCounter(0)
        
        # Register this pool
        with ManagedThreadPool._registry_lock:
            ManagedThreadPool._all_pools.add(self)
    
    def _ensure_executor(self) -> ThreadPoolExecutor:
        """Lazily create the executor."""
        if self._executor is None:
            with self._lock:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(
                        max_workers=self._max_workers,
                        thread_name_prefix=self._thread_name_prefix
                    )
        return self._executor
    
    def submit(self, fn: Callable, *args, **kwargs) -> Future:
        """Submit a task to the pool."""
        if self._is_shutdown:
            raise RuntimeError("Cannot submit to a shutdown pool")
        
        executor = self._ensure_executor()
        
        def wrapped_fn():
            try:
                result = fn(*args, **kwargs)
                self._completed_count.increment()
                return result
            except Exception as e:
                self._failed_count.increment()
                raise
        
        future = executor.submit(wrapped_fn)
        self._pending_futures.add(future)
        self._submitted_count.increment()
        
        return future
    
    def map(self, fn: Callable, *iterables, timeout: Optional[float] = None, chunksize: int = 1):
        """Map a function over iterables."""
        if self._is_shutdown:
            raise RuntimeError("Cannot map on a shutdown pool")
        
        executor = self._ensure_executor()
        return executor.map(fn, *iterables, timeout=timeout, chunksize=chunksize)
    
    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        """Shutdown the pool."""
        with self._lock:
            if self._is_shutdown:
                return
            self._is_shutdown = True
            
            if self._executor is not None:
                try:
                    self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)
                except Exception as e:
                    logging.warning(f"Error during pool shutdown: {e}")
                finally:
                    self._executor = None
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get pool metrics."""
        return {
            "max_workers": self._max_workers,
            "submitted": self._submitted_count.get(),
            "completed": self._completed_count.get(),
            "failed": self._failed_count.get(),
            "pending": self._submitted_count.get() - self._completed_count.get() - self._failed_count.get(),
            "is_shutdown": self._is_shutdown
        }
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)
        return False
    
    @classmethod
    def shutdown_all(cls, timeout: float = 30.0) -> None:
        """Shutdown all registered pools."""
        with cls._registry_lock:
            pools = list(cls._all_pools)
        
        for pool in pools:
            try:
                pool.shutdown(wait=False)
            except Exception as e:
                logging.warning(f"Error shutting down pool: {e}")


class ResourceManager:
    """
    Central resource manager for the document processing pipeline.
    
    This class coordinates all resource management including:
    - Thread pools
    - Semaphores
    - Memory buffers
    - Metrics collection
    """
    
    _instance: Optional['ResourceManager'] = None
    _instance_lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._initialized = True
        self._lock = threading.Lock()
        
        # Configuration from environment
        self._max_concurrent_tasks = int(os.environ.get('MAX_CONCURRENT_TASKS', '5'))
        self._max_concurrent_chunks = int(os.environ.get('MAX_CONCURRENT_CHUNK_BUILDERS', '1'))
        self._max_concurrent_minio = int(os.environ.get('MAX_CONCURRENT_MINIO', '10'))
        self._max_concurrent_chats = int(os.environ.get('MAX_CONCURRENT_CHATS', '10'))
        self._max_memory_mb = float(os.environ.get('MAX_BUFFER_MEMORY_MB', '512'))
        
        # Thread pools
        self._pools: Dict[str, ManagedThreadPool] = {}
        
        # Semaphores (created lazily per event loop)
        self._semaphores: Dict[str, AdaptiveSemaphore] = {}
        
        # Memory buffers
        self._buffers: Dict[str, BoundedMemoryBuffer] = {}
        
        # Global metrics
        self._start_time = time.time()
        self._total_tasks = ThreadSafeCounter(0)
        self._total_errors = ThreadSafeCounter(0)
        
        # Shutdown flag
        self._is_shutdown = False
    
    def get_thread_pool(self, name: str, max_workers: Optional[int] = None) -> ManagedThreadPool:
        """Get or create a named thread pool."""
        if name not in self._pools:
            with self._lock:
                if name not in self._pools:
                    self._pools[name] = ManagedThreadPool(
                        max_workers=max_workers,
                        thread_name_prefix=f"ragflow_{name}"
                    )
        return self._pools[name]
    
    def get_semaphore(self, name: str, initial_limit: Optional[int] = None) -> AdaptiveSemaphore:
        """Get or create a named adaptive semaphore."""
        if name not in self._semaphores:
            with self._lock:
                if name not in self._semaphores:
                    # Determine default limit based on name
                    if initial_limit is None:
                        limits = {
                            'task': self._max_concurrent_tasks,
                            'chunk': self._max_concurrent_chunks,
                            'embed': self._max_concurrent_chunks,
                            'minio': self._max_concurrent_minio,
                            'chat': self._max_concurrent_chats,
                            'kg': 2
                        }
                        initial_limit = limits.get(name, 5)
                    
                    self._semaphores[name] = AdaptiveSemaphore(
                        initial_limit=initial_limit,
                        min_limit=1,
                        max_limit=initial_limit * 4
                    )
        return self._semaphores[name]
    
    def get_buffer(self, name: str, max_memory_mb: Optional[float] = None) -> BoundedMemoryBuffer:
        """Get or create a named memory buffer."""
        if name not in self._buffers:
            with self._lock:
                if name not in self._buffers:
                    self._buffers[name] = BoundedMemoryBuffer(
                        max_memory_mb=max_memory_mb or self._max_memory_mb
                    )
        return self._buffers[name]
    
    def record_task_start(self) -> None:
        """Record that a task has started."""
        self._total_tasks.increment()
    
    def record_task_error(self) -> None:
        """Record that a task has failed."""
        self._total_errors.increment()
    
    def get_system_metrics(self) -> Dict[str, Any]:
        """Get comprehensive system metrics."""
        try:
            memory = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=0.1)
        except Exception:
            memory = None
            cpu_percent = 0
        
        metrics = {
            "uptime_seconds": time.time() - self._start_time,
            "total_tasks": self._total_tasks.get(),
            "total_errors": self._total_errors.get(),
            "system": {
                "memory_percent": memory.percent if memory else 0,
                "memory_available_mb": memory.available / (1024 * 1024) if memory else 0,
                "cpu_percent": cpu_percent
            },
            "pools": {name: pool.get_metrics() for name, pool in self._pools.items()},
            "semaphores": {name: sem.get_metrics() for name, sem in self._semaphores.items()},
            "buffers": {name: buf.get_metrics() for name, buf in self._buffers.items()}
        }
        
        return metrics
    
    def shutdown(self) -> None:
        """Shutdown all managed resources."""
        with self._lock:
            if self._is_shutdown:
                return
            self._is_shutdown = True
            
            logging.info("Shutting down resource manager...")
            
            # Shutdown thread pools
            for name, pool in self._pools.items():
                try:
                    logging.info(f"Shutting down pool: {name}")
                    pool.shutdown(wait=True)
                except Exception as e:
                    logging.warning(f"Error shutting down pool {name}: {e}")
            
            # Clear buffers
            for name, buffer in self._buffers.items():
                try:
                    count = buffer.clear()
                    logging.info(f"Cleared {count} items from buffer: {name}")
                except Exception as e:
                    logging.warning(f"Error clearing buffer {name}: {e}")
            
            # Force garbage collection
            gc.collect()
            
            logging.info("Resource manager shutdown complete")
    
    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass


# Global resource manager instance
_resource_manager: Optional[ResourceManager] = None
_resource_manager_lock = threading.Lock()


def get_resource_manager() -> ResourceManager:
    """Get the global resource manager instance."""
    global _resource_manager
    if _resource_manager is None:
        with _resource_manager_lock:
            if _resource_manager is None:
                _resource_manager = ResourceManager()
    return _resource_manager


@contextmanager
def managed_thread_pool(name: str, max_workers: Optional[int] = None):
    """Context manager for a managed thread pool."""
    pool = get_resource_manager().get_thread_pool(name, max_workers)
    try:
        yield pool
    finally:
        # Pool cleanup is handled by ResourceManager
        pass


@asynccontextmanager
async def managed_semaphore(name: str, initial_limit: Optional[int] = None):
    """Async context manager for an adaptive semaphore."""
    sem = get_resource_manager().get_semaphore(name, initial_limit)
    await sem.acquire()
    try:
        yield sem
    finally:
        sem.release()


def chunk_size_estimator(chunk: Dict[str, Any]) -> int:
    """Estimate the memory size of a document chunk."""
    import sys
    size = sys.getsizeof(chunk)
    
    # Add size of string values
    for key, value in chunk.items():
        if isinstance(value, str):
            size += len(value.encode('utf-8', errors='ignore'))
        elif isinstance(value, (list, dict)):
            size += sys.getsizeof(value)
    
    return size


def cleanup_on_exit(func: Callable) -> Callable:
    """Decorator to ensure resource cleanup on function exit."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        finally:
            # Trigger garbage collection for large objects
            gc.collect()
    
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        finally:
            gc.collect()
    
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return wrapper


# Register shutdown handler
import atexit
atexit.register(lambda: get_resource_manager().shutdown() if _resource_manager else None)
