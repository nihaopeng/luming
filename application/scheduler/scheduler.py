"""
Scheduler for Digital Companion.

This module provides task scheduling, background task management,
and event-driven scheduling for the Digital Companion system.
"""

import asyncio
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """Task status enumeration."""
    PENDING = "pending"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(str, Enum):
    """Task priority enumeration."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ScheduledTask:
    """A scheduled task."""
    
    id: str
    name: str
    function: Callable
    trigger_type: str  # "date", "interval", "cron"
    trigger_args: Dict[str, Any]
    args: List[Any]
    kwargs: Dict[str, Any]
    priority: TaskPriority = TaskPriority.MEDIUM
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = None
    scheduled_for: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """Initialize timestamps."""
        if self.created_at is None:
            self.created_at = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "trigger_type": self.trigger_type,
            "trigger_args": self.trigger_args,
            "priority": self.priority.value,
            "status": self.status.value,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "scheduled_for": self.scheduled_for.isoformat() if self.scheduled_for else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "result": str(self.result) if self.result else None,
            "error": self.error,
            "metadata": self.metadata,
        }
    
    def update_status(self, status: TaskStatus, **kwargs):
        """Update task status and related fields.
        
        Args:
            status: New status
            **kwargs: Additional fields to update
        """
        self.status = status
        
        if status == TaskStatus.RUNNING:
            self.started_at = datetime.now()
        elif status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
            self.completed_at = datetime.now()
        
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)


class Scheduler(ABC):
    """Abstract base class for schedulers."""
    
    @abstractmethod
    async def start(self):
        """Start the scheduler."""
        pass
    
    @abstractmethod
    async def stop(self):
        """Stop the scheduler."""
        pass
    
    @abstractmethod
    async def schedule_task(
        self,
        name: str,
        function: Callable,
        trigger_type: str,
        trigger_args: Dict[str, Any],
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Schedule a task.
        
        Args:
            name: Task name
            function: Function to execute
            trigger_type: Type of trigger ("date", "interval", "cron")
            trigger_args: Trigger arguments
            args: Function arguments
            kwargs: Function keyword arguments
            priority: Task priority
            metadata: Optional task metadata
            
        Returns:
            Task ID
        """
        pass
    
    @abstractmethod
    async def cancel_task(self, task_id: str) -> bool:
        """Cancel a scheduled task.
        
        Args:
            task_id: Task ID
            
        Returns:
            True if cancelled, False if not found
        """
        pass
    
    @abstractmethod
    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        """Get a task by ID.
        
        Args:
            task_id: Task ID
            
        Returns:
            ScheduledTask or None if not found
        """
        pass
    
    @abstractmethod
    async def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        limit: int = 100,
    ) -> List[ScheduledTask]:
        """List scheduled tasks.
        
        Args:
            status: Filter by status
            limit: Maximum number of tasks to return
            
        Returns:
            List of scheduled tasks
        """
        pass


class TaskScheduler(Scheduler):
    """Task scheduler using APScheduler."""
    
    def __init__(
        self,
        max_workers: int = 10,
        timezone: str = "UTC",
        job_store: str = "memory",
    ):
        """Initialize the task scheduler.
        
        Args:
            max_workers: Maximum number of worker threads
            timezone: Timezone for scheduling
            job_store: Job store type ("memory" or "sqlite")
        """
        self.max_workers = max_workers
        self.timezone = timezone
        self.job_store = job_store
        
        # Task storage
        self.tasks: Dict[str, ScheduledTask] = {}
        self.task_lock = threading.RLock()
        
        # APScheduler instance
        self.scheduler: Optional[AsyncIOScheduler] = None
        
        # Event loop
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        
        logger.info(f"Task scheduler initialized (max_workers={max_workers})")
    
    async def start(self):
        """Start the scheduler."""
        if self.scheduler and self.scheduler.running:
            logger.warning("Scheduler already running")
            return
        
        try:
            # Get event loop
            self.loop = asyncio.get_event_loop()
            
            # Configure job stores
            job_stores = {
                "default": {
                    "type": "memory" if self.job_store == "memory" else "sqlalchemy",
                    "url": "sqlite:///jobs.sqlite" if self.job_store == "sqlite" else None,
                }
            }
            
            # Configure executors
            executors = {
                "default": {
                    "type": "threadpool",
                    "max_workers": self.max_workers,
                }
            }
            
            # Create scheduler
            self.scheduler = AsyncIOScheduler(
                jobstores=job_stores,
                executors=executors,
                timezone=self.timezone,
            )
            
            # Start scheduler
            self.scheduler.start()
            
            logger.info("Task scheduler started")
            
        except Exception as e:
            logger.error(f"Failed to start scheduler: {e}")
            raise
    
    async def stop(self):
        """Stop the scheduler."""
        if not self.scheduler or not self.scheduler.running:
            logger.warning("Scheduler not running")
            return
        
        try:
            self.scheduler.shutdown(wait=True)
            self.scheduler = None
            logger.info("Task scheduler stopped")
            
        except Exception as e:
            logger.error(f"Failed to stop scheduler: {e}")
            raise
    
    async def schedule_task(
        self,
        name: str,
        function: Callable,
        trigger_type: str,
        trigger_args: Dict[str, Any],
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Schedule a task.
        
        Args:
            name: Task name
            function: Function to execute
            trigger_type: Type of trigger ("date", "interval", "cron")
            trigger_args: Trigger arguments
            args: Function arguments
            kwargs: Function keyword arguments
            priority: Task priority
            metadata: Optional task metadata
            
        Returns:
            Task ID
            
        Raises:
            ValueError: If trigger type is invalid
            RuntimeError: If scheduler is not running
        """
        if not self.scheduler or not self.scheduler.running:
            raise RuntimeError("Scheduler not running")
        
        # Generate task ID
        task_id = f"task_{int(time.time())}_{hash(name) % 10000:04d}"
        
        # Create trigger
        trigger = self._create_trigger(trigger_type, trigger_args)
        if not trigger:
            raise ValueError(f"Invalid trigger type: {trigger_type}")
        
        # Calculate scheduled time
        scheduled_for = self._calculate_scheduled_time(trigger)
        
        # Create task object
        task = ScheduledTask(
            id=task_id,
            name=name,
            function=function,
            trigger_type=trigger_type,
            trigger_args=trigger_args,
            args=args or [],
            kwargs=kwargs or {},
            priority=priority,
            metadata=metadata,
            scheduled_for=scheduled_for,
        )
        
        # Store task
        with self.task_lock:
            self.tasks[task_id] = task
        
        # Schedule job with APScheduler
        job = self.scheduler.add_job(
            func=self._execute_task_wrapper,
            trigger=trigger,
            args=[task_id],
            id=task_id,
            name=name,
            misfire_grace_time=30,
            coalesce=True,
            max_instances=1,
        )
        
        # Update task status
        task.update_status(TaskStatus.SCHEDULED)
        
        logger.info(f"Task scheduled: {name} (ID: {task_id}, Trigger: {trigger_type})")
        
        return task_id
    
    def _create_trigger(
        self,
        trigger_type: str,
        trigger_args: Dict[str, Any],
    ) -> Optional[Union[DateTrigger, IntervalTrigger, CronTrigger]]:
        """Create a trigger from arguments.
        
        Args:
            trigger_type: Type of trigger
            trigger_args: Trigger arguments
            
        Returns:
            Trigger instance or None if invalid
        """
        try:
            if trigger_type == "date":
                run_date = trigger_args.get("run_date")
                if isinstance(run_date, str):
                    run_date = datetime.fromisoformat(run_date.replace("Z", "+00:00"))
                return DateTrigger(run_date=run_date)
            
            elif trigger_type == "interval":
                return IntervalTrigger(
                    weeks=trigger_args.get("weeks", 0),
                    days=trigger_args.get("days", 0),
                    hours=trigger_args.get("hours", 0),
                    minutes=trigger_args.get("minutes", 0),
                    seconds=trigger_args.get("seconds", 0),
                    start_date=trigger_args.get("start_date"),
                    end_date=trigger_args.get("end_date"),
                    timezone=trigger_args.get("timezone"),
                )
            
            elif trigger_type == "cron":
                return CronTrigger(
                    year=trigger_args.get("year"),
                    month=trigger_args.get("month"),
                    day=trigger_args.get("day"),
                    week=trigger_args.get("week"),
                    day_of_week=trigger_args.get("day_of_week"),
                    hour=trigger_args.get("hour"),
                    minute=trigger_args.get("minute"),
                    second=trigger_args.get("second"),
                    start_date=trigger_args.get("start_date"),
                    end_date=trigger_args.get("end_date"),
                    timezone=trigger_args.get("timezone"),
                )
            
            else:
                return None
                
        except Exception as e:
            logger.error(f"Failed to create trigger: {e}")
            return None
    
    def _calculate_scheduled_time(
        self,
        trigger: Union[DateTrigger, IntervalTrigger, CronTrigger],
    ) -> Optional[datetime]:
        """Calculate when a trigger will fire next.
        
        Args:
            trigger: Trigger instance
            
        Returns:
            Next fire time or None if cannot calculate
        """
        try:
            if hasattr(trigger, "get_next_fire_time"):
                return trigger.get_next_fire_time(None, datetime.now())
            return None
        except Exception:
            return None
    
    async def _execute_task_wrapper(self, task_id: str):
        """Wrapper function for task execution.
        
        Args:
            task_id: Task ID
        """
        with self.task_lock:
            task = self.tasks.get(task_id)
            if not task:
                logger.warning(f"Task not found: {task_id}")
                return
        
        # Update task status
        task.update_status(TaskStatus.RUNNING)
        
        try:
            # Execute task
            if asyncio.iscoroutinefunction(task.function):
                result = await task.function(*task.args, **task.kwargs)
            else:
                # Run synchronous function in thread pool
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: task.function(*task.args, **task.kwargs)
                )
            
            # Update task with result
            task.update_status(
                TaskStatus.COMPLETED,
                result=result,
            )
            
            logger.info(f"Task completed: {task.name} (ID: {task_id})")
            
        except Exception as e:
            # Update task with error
            task.update_status(
                TaskStatus.FAILED,
                error=str(e),
            )
            
            logger.error(f"Task failed: {task.name} (ID: {task_id}): {e}")
    
    async def cancel_task(self, task_id: str) -> bool:
        """Cancel a scheduled task.
        
        Args:
            task_id: Task ID
            
        Returns:
            True if cancelled, False if not found
        """
        with self.task_lock:
            task = self.tasks.get(task_id)
            if not task:
                logger.warning(f"Task not found for cancellation: {task_id}")
                return False
            
            # Check if task can be cancelled
            if task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
                logger.warning(f"Task already in final state: {task.status}")
                return False
            
            # Remove from APScheduler
            if self.scheduler:
                try:
                    self.scheduler.remove_job(task_id)
                except Exception as e:
                    logger.warning(f"Failed to remove job from scheduler: {e}")
            
            # Update task status
            task.update_status(TaskStatus.CANCELLED)
            
            logger.info(f"Task cancelled: {task.name} (ID: {task_id})")
            return True
    
    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        """Get a task by ID.
        
        Args:
            task_id: Task ID
            
        Returns:
            ScheduledTask or None if not found
        """
        with self.task_lock:
            return self.tasks.get(task_id)
    
    async def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        limit: int = 100,
    ) -> List[ScheduledTask]:
        """List scheduled tasks.
        
        Args:
            status: Filter by status
            limit: Maximum number of tasks to return
            
        Returns:
            List of scheduled tasks
        """
        with self.task_lock:
            tasks = list(self.tasks.values())
            
            if status:
                tasks = [t for t in tasks if t.status == status]
            
            # Sort by creation time (newest first)
            tasks.sort(key=lambda t: t.created_at, reverse=True)
            
            return tasks[:limit]
    
    async def schedule_daily_task(
        self,
        name: str,
        function: Callable,
        hour: int = 0,
        minute: int = 0,
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Schedule a daily task.
        
        Args:
            name: Task name
            function: Function to execute
            hour: Hour to run (0-23)
            minute: Minute to run (0-59)
            args: Function arguments
            kwargs: Function keyword arguments
            priority: Task priority
            metadata: Optional task metadata
            
        Returns:
            Task ID
        """
        return await self.schedule_task(
            name=name,
            function=function,
            trigger_type="cron",
            trigger_args={"hour": hour, "minute": minute},
            args=args,
            kwargs=kwargs,
            priority=priority,
            metadata=metadata,
        )
    
    async def schedule_hourly_task(
        self,
        name: str,
        function: Callable,
        minute: int = 0,
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Schedule an hourly task.
        
        Args:
            name: Task name
            function: Function to execute
            minute: Minute to run (0-59)
            args: Function arguments
            kwargs: Function keyword arguments
            priority: Task priority
            metadata: Optional task metadata
            
        Returns:
            Task ID
        """
        return await self.schedule_task(
            name=name,
            function=function,
            trigger_type="cron",
            trigger_args={"minute": minute},
            args=args,
            kwargs=kwargs,
            priority=priority,
            metadata=metadata,
        )
    
    async def schedule_interval_task(
        self,
        name: str,
        function: Callable,
        seconds: int = 60,
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Schedule an interval task.
        
        Args:
            name: Task name
            function: Function to execute
            seconds: Interval in seconds
            args: Function arguments
            kwargs: Function keyword arguments
            priority: Task priority
            metadata: Optional task metadata
            
        Returns:
            Task ID
        """
        return await self.schedule_task(
            name=name,
            function=function,
            trigger_type="interval",
            trigger_args={"seconds": seconds},
            args=args,
            kwargs=kwargs,
            priority=priority,
            metadata=metadata,
        )
    
    async def run_once(
        self,
        name: str,
        function: Callable,
        delay_seconds: int = 0,
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run a task once after a delay.
        
        Args:
            name: Task name
            function: Function to execute
            delay_seconds: Delay in seconds
            args: Function arguments
            kwargs: Function keyword arguments
            priority: Task priority
            metadata: Optional task metadata
            
        Returns:
            Task ID
        """
        run_date = datetime.now() + timedelta(seconds=delay_seconds)
        
        return await self.schedule_task(
            name=name,
            function=function,
            trigger_type="date",
            trigger_args={"run_date": run_date.isoformat()},
            args=args,
            kwargs=kwargs,
            priority=priority,
            metadata=metadata,
        )
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get scheduler statistics.
        
        Returns:
            Statistics dictionary
        """
        with self.task_lock:
            total_tasks = len(self.tasks)
            
            status_counts = {}
            for task in self.tasks.values():
                status = task.status.value
                status_counts[status] = status_counts.get(status, 0) + 1
            
            return {
                "total_tasks": total_tasks,
                "status_counts": status_counts,
                "scheduler_running": self.scheduler is not None and self.scheduler.running,
                "max_workers": self.max_workers,
                "timezone": self.timezone,
            }


# Global scheduler instance
_default_scheduler: Optional[TaskScheduler] = None


def get_scheduler() -> TaskScheduler:
    """Get the global scheduler instance.
    
    Returns:
        TaskScheduler instance
    """
    global _default_scheduler
    if _default_scheduler is None:
        _default_scheduler = TaskScheduler()
    return _default_scheduler


async def start_scheduler():
    """Start the global scheduler."""
    scheduler = get_scheduler()
    await scheduler.start()


async def stop_scheduler():
    """Stop the global scheduler."""
    scheduler = get_scheduler()
    await scheduler.stop()