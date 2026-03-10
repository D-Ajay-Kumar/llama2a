"""
Task Manager - Handles task/checklist management and persistence.
This is the source of truth for execution state and progress tracking.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any, List
import threading


logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Status of a task in the checklist."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class TaskPriority(Enum):
    """Priority levels for tasks."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Task:
    """Represents a single task in the execution checklist."""
    id: str
    title: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.MEDIUM
    dependencies: List[str] = field(default_factory=list)
    assigned_agent: Optional[str] = None
    output: Optional[str] = None
    error: Optional[str] = None
    files_to_create: List[str] = field(default_factory=list)
    files_to_modify: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary for serialization."""
        data = asdict(self)
        data['status'] = self.status.value
        data['priority'] = self.priority.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Task':
        """Create task from dictionary."""
        data['status'] = TaskStatus(data.get('status', 'pending'))
        data['priority'] = TaskPriority(data.get('priority', 'medium'))
        return cls(**data)
    
    def can_start(self, completed_task_ids: set) -> bool:
        """Check if task can start (all dependencies completed)."""
        return all(dep in completed_task_ids for dep in self.dependencies)
    
    def mark_in_progress(self):
        """Mark task as in progress."""
        self.status = TaskStatus.IN_PROGRESS
        self.started_at = datetime.now().isoformat()
    
    def mark_completed(self, output: Optional[str] = None):
        """Mark task as completed."""
        self.status = TaskStatus.COMPLETED
        self.completed_at = datetime.now().isoformat()
        if output:
            self.output = output
    
    def mark_failed(self, error: str):
        """Mark task as failed."""
        self.status = TaskStatus.FAILED
        self.error = error
        self.retry_count += 1
    
    def can_retry(self) -> bool:
        """Check if task can be retried."""
        return self.retry_count < self.max_retries


@dataclass
class Checklist:
    """A complete checklist containing multiple tasks."""
    id: str
    name: str
    description: str
    tasks: List[Task] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert checklist to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tasks": [t.to_dict() for t in self.tasks],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Checklist':
        """Create checklist from dictionary."""
        tasks = [Task.from_dict(t) for t in data.get('tasks', [])]
        return cls(
            id=data['id'],
            name=data['name'],
            description=data.get('description', ''),
            tasks=tasks,
            created_at=data.get('created_at', datetime.now().isoformat()),
            updated_at=data.get('updated_at', datetime.now().isoformat()),
            metadata=data.get('metadata', {})
        )


class TaskManager:
    """
    Manages task checklists, persistence, and execution state.
    Thread-safe with file-based persistence.
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the TaskManager.
        
        Args:
            data_dir: Directory for storing checklist and state files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.checklist_file = self.data_dir / "checklist.json"
        self.state_file = self.data_dir / "state.json"
        self.log_dir = self.data_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        
        self._lock = threading.RLock()
        self.current_checklist: Optional[Checklist] = None
        
        self._load_state()
        logger.info(f"TaskManager initialized with data_dir: {data_dir}")
    
    def _load_state(self):
        """Load state from disk."""
        if self.checklist_file.exists():
            try:
                with open(self.checklist_file, 'r') as f:
                    data = json.load(f)
                    self.current_checklist = Checklist.from_dict(data)
                    logger.info(f"Loaded checklist: {self.current_checklist.name}")
            except Exception as e:
                logger.error(f"Failed to load checklist: {e}")
    
    def _save_state(self):
        """Save state to disk."""
        with self._lock:
            if self.current_checklist:
                self.current_checklist.updated_at = datetime.now().isoformat()
                with open(self.checklist_file, 'w') as f:
                    json.dump(self.current_checklist.to_dict(), f, indent=2)
                logger.debug("Saved checklist to disk")
    
    def create_checklist(
        self,
        name: str,
        description: str,
        tasks: Optional[List[Dict[str, Any]]] = None
    ) -> Checklist:
        """
        Create a new checklist.
        
        Args:
            name: Checklist name
            description: Checklist description
            tasks: Optional list of task dictionaries
        """
        with self._lock:
            checklist_id = f"checklist_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            task_objects = []
            if tasks:
                for i, task_data in enumerate(tasks):
                    task = Task(
                        id=task_data.get('id', f"task_{i+1}"),
                        title=task_data.get('title', f"Task {i+1}"),
                        description=task_data.get('description', ''),
                        priority=TaskPriority(task_data.get('priority', 'medium')),
                        dependencies=task_data.get('dependencies', []),
                        files_to_create=task_data.get('files_to_create', []),
                        files_to_modify=task_data.get('files_to_modify', []),
                        metadata=task_data.get('metadata', {})
                    )
                    task_objects.append(task)
            
            self.current_checklist = Checklist(
                id=checklist_id,
                name=name,
                description=description,
                tasks=task_objects
            )
            
            self._save_state()
            logger.info(f"Created new checklist: {name} with {len(task_objects)} tasks")
            
            return self.current_checklist
    
    def load_checklist_from_dict(self, data: Dict[str, Any]) -> Checklist:
        """Load a checklist from a dictionary (e.g., from planner output)."""
        with self._lock:
            self.current_checklist = Checklist.from_dict(data)
            self._save_state()
            return self.current_checklist
    
    def add_task(self, task: Task) -> None:
        """Add a task to the current checklist."""
        with self._lock:
            if not self.current_checklist:
                raise ValueError("No active checklist")
            
            self.current_checklist.tasks.append(task)
            self._save_state()
            logger.info(f"Added task: {task.title}")
    
    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        if not self.current_checklist:
            return None
        
        for task in self.current_checklist.tasks:
            if task.id == task_id:
                return task
        return None
    
    def get_next_task(self) -> Optional[Task]:
        """
        Get the next available task to execute.
        Returns the first pending task whose dependencies are completed.
        """
        with self._lock:
            if not self.current_checklist:
                return None
            
            completed_ids = {
                t.id for t in self.current_checklist.tasks
                if t.status == TaskStatus.COMPLETED
            }
            
            # Sort by priority (critical first)
            priority_order = {
                TaskPriority.CRITICAL: 0,
                TaskPriority.HIGH: 1,
                TaskPriority.MEDIUM: 2,
                TaskPriority.LOW: 3
            }
            
            pending_tasks = [
                t for t in self.current_checklist.tasks
                if t.status == TaskStatus.PENDING and t.can_start(completed_ids)
            ]
            
            pending_tasks.sort(key=lambda t: priority_order.get(t.priority, 2))
            
            return pending_tasks[0] if pending_tasks else None
    
    def get_in_progress_tasks(self) -> List[Task]:
        """Get all tasks currently in progress."""
        if not self.current_checklist:
            return []
        return [
            t for t in self.current_checklist.tasks
            if t.status == TaskStatus.IN_PROGRESS
        ]
    
    def get_failed_tasks(self) -> List[Task]:
        """Get all failed tasks (including those that exhausted retries)."""
        if not self.current_checklist:
            return []
        return [
            t for t in self.current_checklist.tasks
            if t.status == TaskStatus.FAILED
        ]
    
    def get_retryable_failed_tasks(self) -> List[Task]:
        """Get failed tasks that can still be retried."""
        if not self.current_checklist:
            return []
        return [
            t for t in self.current_checklist.tasks
            if t.status == TaskStatus.FAILED and t.can_retry()
        ]
    
    def update_task_status(
        self,
        task_id: str,
        status: TaskStatus,
        output: Optional[str] = None,
        error: Optional[str] = None
    ) -> bool:
        """
        Update a task's status.
        
        Returns True if successful.
        """
        with self._lock:
            task = self.get_task(task_id)
            if not task:
                logger.error(f"Task not found: {task_id}")
                return False
            
            if status == TaskStatus.IN_PROGRESS:
                task.mark_in_progress()
            elif status == TaskStatus.COMPLETED:
                task.mark_completed(output)
            elif status == TaskStatus.FAILED:
                task.mark_failed(error or "Unknown error")
            else:
                task.status = status
            
            self._save_state()
            self._log_task_event(task_id, status.value, output, error)
            logger.info(f"Task {task_id} status updated to {status.value}")
            
            return True
    
    def _log_task_event(
        self,
        task_id: str,
        event: str,
        output: Optional[str] = None,
        error: Optional[str] = None
    ):
        """Log a task event to the task log file."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "task_id": task_id,
            "event": event,
            "output": output[:500] if output else None,
            "error": error
        }
        
        log_file = self.log_dir / f"task_{task_id}.log"
        with open(log_file, 'a') as f:
            f.write(json.dumps(log_entry) + "\n")
    
    def get_progress(self) -> Dict[str, Any]:
        """Get overall progress statistics."""
        if not self.current_checklist:
            return {"error": "No active checklist"}
        
        tasks = self.current_checklist.tasks
        total = len(tasks)
        
        if total == 0:
            return {
                "total": 0,
                "completed": 0,
                "pending": 0,
                "in_progress": 0,
                "failed": 0,
                "percent_complete": 0
            }
        
        completed = sum(1 for t in tasks if t.status == TaskStatus.COMPLETED)
        pending = sum(1 for t in tasks if t.status == TaskStatus.PENDING)
        in_progress = sum(1 for t in tasks if t.status == TaskStatus.IN_PROGRESS)
        failed = sum(1 for t in tasks if t.status == TaskStatus.FAILED)
        
        return {
            "total": total,
            "completed": completed,
            "pending": pending,
            "in_progress": in_progress,
            "failed": failed,
            "percent_complete": round((completed / total) * 100, 1),
            "checklist_name": self.current_checklist.name
        }
    
    def is_complete(self) -> bool:
        """Check if all tasks are completed."""
        if not self.current_checklist:
            return False
        
        return all(
            t.status == TaskStatus.COMPLETED
            for t in self.current_checklist.tasks
        )
    
    def has_failed_tasks(self) -> bool:
        """Check if there are any failed tasks."""
        if not self.current_checklist:
            return False
        
        return any(
            t.status == TaskStatus.FAILED
            for t in self.current_checklist.tasks
        )
    
    def reset_failed_tasks(self) -> int:
        """Reset all failed tasks to pending. Returns count of reset tasks."""
        with self._lock:
            if not self.current_checklist:
                return 0
            
            count = 0
            for task in self.current_checklist.tasks:
                if task.status == TaskStatus.FAILED and task.can_retry():
                    task.status = TaskStatus.PENDING
                    task.error = None
                    count += 1
            
            if count > 0:
                self._save_state()
            
            logger.info(f"Reset {count} failed tasks to pending")
            return count
    
    def clear_checklist(self):
        """Clear the current checklist."""
        with self._lock:
            self.current_checklist = None
            if self.checklist_file.exists():
                self.checklist_file.unlink()
            logger.info("Cleared checklist")
    
    def export_checklist_markdown(self) -> str:
        """Export checklist as markdown for human readability."""
        if not self.current_checklist:
            return "No active checklist"
        
        cl = self.current_checklist
        lines = [
            f"# {cl.name}",
            f"\n{cl.description}\n",
            f"Created: {cl.created_at}",
            f"Updated: {cl.updated_at}\n",
            "## Tasks\n"
        ]
        
        status_icons = {
            TaskStatus.PENDING: "⬜",
            TaskStatus.IN_PROGRESS: "🔄",
            TaskStatus.COMPLETED: "✅",
            TaskStatus.FAILED: "❌",
            TaskStatus.BLOCKED: "🚫",
            TaskStatus.SKIPPED: "⏭️"
        }
        
        for task in cl.tasks:
            icon = status_icons.get(task.status, "⬜")
            lines.append(f"- {icon} **{task.id}**: {task.title}")
            lines.append(f"  - Status: {task.status.value}")
            if task.description:
                lines.append(f"  - Description: {task.description}")
            if task.dependencies:
                lines.append(f"  - Depends on: {', '.join(task.dependencies)}")
            if task.error:
                lines.append(f"  - Error: {task.error}")
            lines.append("")
        
        progress = self.get_progress()
        lines.extend([
            "\n## Progress",
            f"- Total: {progress['total']}",
            f"- Completed: {progress['completed']}",
            f"- In Progress: {progress['in_progress']}",
            f"- Pending: {progress['pending']}",
            f"- Failed: {progress['failed']}",
            f"- **{progress['percent_complete']}% Complete**"
        ])
        
        return "\n".join(lines)
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get a summary of the current state for the contractor."""
        progress = self.get_progress()
        
        return {
            "has_checklist": self.current_checklist is not None,
            "checklist_name": self.current_checklist.name if self.current_checklist else None,
            "progress": progress,
            "is_complete": self.is_complete(),
            "has_failures": self.has_failed_tasks(),
            "next_task": self.get_next_task().to_dict() if self.get_next_task() else None,
            "in_progress_count": len(self.get_in_progress_tasks())
        }
