import calendar
import threading
import time
import uuid
from datetime import datetime
from typing import Dict, Optional, Any
from enum import Enum

from app.logger_definition import logger


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Task:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.status = TaskStatus.PENDING
        self.created_at = datetime.utcnow().isoformat()
        self.started_at: Optional[str] = None
        self.completed_at: Optional[str] = None
        self.error: Optional[str] = None
        self.result: Optional[Any] = None
        self._lock = threading.Lock()
        self.cancelled: bool = False

    
    def start(self):
        with self._lock:
            self.status = TaskStatus.RUNNING
            self.started_at = datetime.utcnow().isoformat()
    
    def complete(self, result: Any):
        with self._lock:
            self.status = TaskStatus.COMPLETED
            self.completed_at = datetime.utcnow().isoformat()
            self.result = result
    
    def fail(self, error: str):
        with self._lock:
            self.status = TaskStatus.FAILED
            self.completed_at = datetime.utcnow().isoformat()
            self.error = error

    def cancel(self):
        with self._lock:
            self.cancelled = True
    
    def to_dict(self) -> Dict:
        with self._lock:
            return {
                "task_id": self.task_id,
                "status": self.status.value,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "completed_at": self.completed_at,
                "error": self.error,
                "result": self.result
            }


class TaskManager:

    def __init__(self, max_tasks: int = 1000, cleanup_interval: int = 3600):
        self._tasks: Dict[str, Task] = {}
        self._lock = threading.Lock()
        self._max_tasks = max_tasks
        self._cleanup_interval = cleanup_interval
        self._last_cleanup = time.time()
    
    def create_task(self) -> str:
        task_id = str(uuid.uuid4())
        task = Task(task_id)
        
        with self._lock:
            if time.time() - self._last_cleanup > self._cleanup_interval:
                self._cleanup_old_tasks()
            
            if len(self._tasks) >= self._max_tasks:
                self._remove_oldest_completed()
            
            self._tasks[task_id] = task
        
        logger.info(f"Created task {task_id}")
        return task_id
    
    def get_task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            return self._tasks.get(task_id)
    
    def start_task(self, task_id: str):
        task = self.get_task(task_id)
        if task:
            task.start()
            logger.info(f"Started task {task_id}")
        else:
            logger.warning(f"Attempted to start non-existent task {task_id}")
    
    def complete_task(self, task_id: str, result: Any):
        task = self.get_task(task_id)
        if task:
            task.complete(result)
            logger.info(f"Completed task {task_id}")
        else:
            logger.warning(f"Attempted to complete non-existent task {task_id}")

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            task.cancel()
            logger.info(f"Cancellation requested for task {task_id}")
            return True

    def fail_task(self, task_id: str, error: str):
        task = self.get_task(task_id)
        if task:
            task.fail(error)
            logger.error(f"Failed task {task_id}: {error}")
        else:
            logger.warning(f"Attempted to fail non-existent task {task_id}")
    
    def _cleanup_old_tasks(self):
        cutoff_time = time.time() - 3600
        tasks_to_remove = []
        
        for task_id, task in self._tasks.items():
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED) and task.completed_at:
                try:
                    completed_str = task.completed_at
                    if 'Z' in completed_str:
                        completed_str = completed_str.replace('Z', '+00:00')
                    elif '+' not in completed_str and '-' not in completed_str[-6:]:
                        completed_str = completed_str + '+00:00'
                    
                    completed_time = datetime.fromisoformat(completed_str)
                    if completed_time.tzinfo is None:
                        completed_timestamp = calendar.timegm(completed_time.timetuple())
                    else:
                        completed_timestamp = completed_time.timestamp()
                    
                    if completed_timestamp < cutoff_time:
                        tasks_to_remove.append(task_id)
                except (ValueError, AttributeError, TypeError) as e:
                    logger.debug(f"Could not parse completed_at for task {task_id}: {e}")
                    pass
        
        for task_id in tasks_to_remove:
            del self._tasks[task_id]
        
        if tasks_to_remove:
            logger.info(f"Cleaned up {len(tasks_to_remove)} old tasks")
        
        self._last_cleanup = time.time()
    
    def _remove_oldest_completed(self):
        sorted_tasks = sorted(
            self._tasks.items(),
            key=lambda x: x[1].created_at
        )
        
        removed = 0
        for task_id, task in sorted_tasks:
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED) and removed < 10:
                del self._tasks[task_id]
                removed += 1
        
        if removed:
            logger.info(f"Removed {removed} oldest completed tasks to make room")


task_manager = TaskManager()

