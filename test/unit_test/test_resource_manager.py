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
Unit tests for the resource manager module.

These tests verify:
- Thread-safe counter operations
- Adaptive semaphore behavior
- Bounded memory buffer functionality
- Managed thread pool lifecycle
- Resource manager singleton behavior
"""

import asyncio
import gc
import sys
import threading
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch, MagicMock

# Add the project root to the path
sys.path.insert(0, '/workspace/project/ragflow')

from common.resource_manager import (
    ThreadSafeCounter,
    AdaptiveSemaphore,
    BoundedMemoryBuffer,
    ManagedThreadPool,
    ResourceManager,
    get_resource_manager,
    chunk_size_estimator
)


class TestThreadSafeCounter(unittest.TestCase):
    """Tests for ThreadSafeCounter class."""
    
    def test_initial_value(self):
        """Test counter initialization."""
        counter = ThreadSafeCounter(10)
        self.assertEqual(counter.get(), 10)
    
    def test_increment(self):
        """Test counter increment."""
        counter = ThreadSafeCounter(0)
        result = counter.increment(5)
        self.assertEqual(result, 5)
        self.assertEqual(counter.get(), 5)
    
    def test_decrement(self):
        """Test counter decrement."""
        counter = ThreadSafeCounter(10)
        result = counter.decrement(3)
        self.assertEqual(result, 7)
        self.assertEqual(counter.get(), 7)
    
    def test_set(self):
        """Test counter set."""
        counter = ThreadSafeCounter(0)
        counter.set(100)
        self.assertEqual(counter.get(), 100)
    
    def test_compare_and_swap_success(self):
        """Test successful compare and swap."""
        counter = ThreadSafeCounter(5)
        result = counter.compare_and_swap(5, 10)
        self.assertTrue(result)
        self.assertEqual(counter.get(), 10)
    
    def test_compare_and_swap_failure(self):
        """Test failed compare and swap."""
        counter = ThreadSafeCounter(5)
        result = counter.compare_and_swap(3, 10)
        self.assertFalse(result)
        self.assertEqual(counter.get(), 5)
    
    def test_thread_safety(self):
        """Test thread safety with concurrent operations."""
        counter = ThreadSafeCounter(0)
        num_threads = 10
        increments_per_thread = 1000
        
        def increment_many():
            for _ in range(increments_per_thread):
                counter.increment()
        
        threads = [threading.Thread(target=increment_many) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        expected = num_threads * increments_per_thread
        self.assertEqual(counter.get(), expected)


class TestBoundedMemoryBuffer(unittest.TestCase):
    """Tests for BoundedMemoryBuffer class."""
    
    def test_put_and_get(self):
        """Test basic put and get operations."""
        buffer = BoundedMemoryBuffer(max_memory_mb=1.0, max_items=100)
        buffer.put("test_item")
        result = buffer.get(timeout=1.0)
        self.assertEqual(result, "test_item")
    
    def test_get_timeout(self):
        """Test get with timeout on empty buffer."""
        buffer = BoundedMemoryBuffer(max_memory_mb=1.0, max_items=100)
        result = buffer.get(timeout=0.1)
        self.assertIsNone(result)
    
    def test_max_items_limit(self):
        """Test that buffer respects max items limit."""
        buffer = BoundedMemoryBuffer(max_memory_mb=100.0, max_items=5)
        
        # Fill the buffer
        for i in range(5):
            self.assertTrue(buffer.put(f"item_{i}", timeout=0.1))
        
        # This should timeout because buffer is full
        result = buffer.put("overflow_item", timeout=0.1)
        self.assertFalse(result)
    
    def test_get_batch(self):
        """Test batch retrieval."""
        buffer = BoundedMemoryBuffer(max_memory_mb=1.0, max_items=100)
        
        # Add items
        for i in range(10):
            buffer.put(f"item_{i}")
        
        # Get batch
        batch = buffer.get_batch(max_items=5, timeout=1.0)
        self.assertEqual(len(batch), 5)
    
    def test_qsize(self):
        """Test queue size reporting."""
        buffer = BoundedMemoryBuffer(max_memory_mb=1.0, max_items=100)
        
        for i in range(5):
            buffer.put(f"item_{i}")
        
        self.assertEqual(buffer.qsize(), 5)
    
    def test_clear(self):
        """Test buffer clearing."""
        buffer = BoundedMemoryBuffer(max_memory_mb=1.0, max_items=100)
        
        for i in range(5):
            buffer.put(f"item_{i}")
        
        count = buffer.clear()
        self.assertEqual(count, 5)
        self.assertEqual(buffer.qsize(), 0)
    
    def test_metrics(self):
        """Test metrics collection."""
        buffer = BoundedMemoryBuffer(max_memory_mb=1.0, max_items=100)
        
        for i in range(3):
            buffer.put(f"item_{i}")
        
        buffer.get()
        
        metrics = buffer.get_metrics()
        self.assertEqual(metrics["current_items"], 2)
        self.assertEqual(metrics["total_items_processed"], 1)


class TestManagedThreadPool(unittest.TestCase):
    """Tests for ManagedThreadPool class."""
    
    def test_submit_and_result(self):
        """Test task submission and result retrieval."""
        pool = ManagedThreadPool(max_workers=2)
        
        def add(a, b):
            return a + b
        
        future = pool.submit(add, 2, 3)
        result = future.result(timeout=5.0)
        self.assertEqual(result, 5)
        
        pool.shutdown()
    
    def test_context_manager(self):
        """Test context manager usage."""
        with ManagedThreadPool(max_workers=2) as pool:
            future = pool.submit(lambda x: x * 2, 5)
            result = future.result(timeout=5.0)
            self.assertEqual(result, 10)
    
    def test_metrics(self):
        """Test metrics collection."""
        pool = ManagedThreadPool(max_workers=2)
        
        futures = []
        for i in range(5):
            futures.append(pool.submit(lambda x: x, i))
        
        # Wait for all to complete
        for f in futures:
            f.result(timeout=5.0)
        
        metrics = pool.get_metrics()
        self.assertEqual(metrics["submitted"], 5)
        self.assertEqual(metrics["completed"], 5)
        self.assertEqual(metrics["failed"], 0)
        
        pool.shutdown()
    
    def test_shutdown_prevents_new_submissions(self):
        """Test that shutdown prevents new task submissions."""
        pool = ManagedThreadPool(max_workers=2)
        pool.shutdown()
        
        with self.assertRaises(RuntimeError):
            pool.submit(lambda: None)
    
    def test_failed_task_tracking(self):
        """Test that failed tasks are tracked."""
        pool = ManagedThreadPool(max_workers=2)
        
        def failing_task():
            raise ValueError("Test error")
        
        future = pool.submit(failing_task)
        
        with self.assertRaises(ValueError):
            future.result(timeout=5.0)
        
        metrics = pool.get_metrics()
        self.assertEqual(metrics["failed"], 1)
        
        pool.shutdown()


class TestAdaptiveSemaphore(unittest.TestCase):
    """Tests for AdaptiveSemaphore class."""
    
    def test_acquire_release(self):
        """Test basic acquire and release."""
        async def test():
            sem = AdaptiveSemaphore(initial_limit=2)
            
            await sem.acquire()
            self.assertEqual(sem.active_count, 1)
            
            sem.release()
            self.assertEqual(sem.active_count, 0)
        
        asyncio.run(test())
    
    def test_context_manager(self):
        """Test async context manager usage."""
        async def test():
            sem = AdaptiveSemaphore(initial_limit=2)
            
            async with sem:
                self.assertEqual(sem.active_count, 1)
            
            self.assertEqual(sem.active_count, 0)
        
        asyncio.run(test())
    
    def test_concurrent_limit(self):
        """Test that semaphore limits concurrent access."""
        async def test():
            sem = AdaptiveSemaphore(initial_limit=2)
            active_count = ThreadSafeCounter(0)
            max_concurrent = ThreadSafeCounter(0)
            
            async def worker():
                async with sem:
                    current = active_count.increment()
                    if current > max_concurrent.get():
                        max_concurrent.set(current)
                    await asyncio.sleep(0.1)
                    active_count.decrement()
            
            # Run 10 workers concurrently
            await asyncio.gather(*[worker() for _ in range(10)])
            
            # Max concurrent should be limited to 2
            self.assertLessEqual(max_concurrent.get(), 2)
        
        asyncio.run(test())
    
    def test_metrics(self):
        """Test metrics collection."""
        async def test():
            sem = AdaptiveSemaphore(initial_limit=5)
            
            for _ in range(3):
                await sem.acquire()
                sem.release()
            
            metrics = sem.get_metrics()
            self.assertEqual(metrics["total_acquisitions"], 3)
            self.assertEqual(metrics["current_limit"], 5)
        
        asyncio.run(test())


class TestResourceManager(unittest.TestCase):
    """Tests for ResourceManager class."""
    
    def test_singleton(self):
        """Test that ResourceManager is a singleton."""
        rm1 = ResourceManager()
        rm2 = ResourceManager()
        self.assertIs(rm1, rm2)
    
    def test_get_thread_pool(self):
        """Test thread pool retrieval."""
        rm = get_resource_manager()
        pool1 = rm.get_thread_pool("test_pool")
        pool2 = rm.get_thread_pool("test_pool")
        self.assertIs(pool1, pool2)
    
    def test_get_semaphore(self):
        """Test semaphore retrieval."""
        rm = get_resource_manager()
        sem1 = rm.get_semaphore("test_sem", 5)
        sem2 = rm.get_semaphore("test_sem")
        self.assertIs(sem1, sem2)
    
    def test_get_buffer(self):
        """Test buffer retrieval."""
        rm = get_resource_manager()
        buf1 = rm.get_buffer("test_buf")
        buf2 = rm.get_buffer("test_buf")
        self.assertIs(buf1, buf2)
    
    def test_task_tracking(self):
        """Test task start and error tracking."""
        rm = get_resource_manager()
        initial_tasks = rm._total_tasks.get()
        initial_errors = rm._total_errors.get()
        
        rm.record_task_start()
        rm.record_task_start()
        rm.record_task_error()
        
        self.assertEqual(rm._total_tasks.get(), initial_tasks + 2)
        self.assertEqual(rm._total_errors.get(), initial_errors + 1)
    
    @patch('psutil.virtual_memory')
    @patch('psutil.cpu_percent')
    def test_system_metrics(self, mock_cpu, mock_memory):
        """Test system metrics collection."""
        mock_memory.return_value = MagicMock(percent=50.0, available=1024*1024*1024)
        mock_cpu.return_value = 25.0
        
        rm = get_resource_manager()
        metrics = rm.get_system_metrics()
        
        self.assertIn("uptime_seconds", metrics)
        self.assertIn("total_tasks", metrics)
        self.assertIn("system", metrics)
        self.assertIn("pools", metrics)
        self.assertIn("semaphores", metrics)
        self.assertIn("buffers", metrics)


class TestChunkSizeEstimator(unittest.TestCase):
    """Tests for chunk_size_estimator function."""
    
    def test_dict_estimation(self):
        """Test size estimation for dictionary."""
        chunk = {
            "content_with_weight": "This is some test content",
            "doc_id": "test_doc_123",
            "kb_id": "kb_456"
        }
        
        size = chunk_size_estimator(chunk)
        self.assertGreater(size, 0)
    
    def test_large_content(self):
        """Test that larger content results in larger size estimate."""
        small_chunk = {"content_with_weight": "small"}
        large_chunk = {"content_with_weight": "x" * 10000}
        
        small_size = chunk_size_estimator(small_chunk)
        large_size = chunk_size_estimator(large_chunk)
        
        self.assertGreater(large_size, small_size)


if __name__ == "__main__":
    unittest.main()
