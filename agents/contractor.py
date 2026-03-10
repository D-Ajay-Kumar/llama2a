"""
Contractor Agent - The central orchestrator of the multi-agent system.
Manages workflow execution, coordinates agents, and runs the continuous control loop.
"""

import json
import logging
import time
import signal
import sys
from typing import Optional, Dict, Any, List, Callable
from pathlib import Path
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field

from core.agent_base import AgentBase, AgentContext, AgentResult, AgentStatus, AgentRegistry
from core.llm_client import OllamaClient
from core.task_manager import TaskManager, TaskStatus, Task
from agents.planner import PlannerAgent
from agents.coder import CoderAgent


logger = logging.getLogger(__name__)


class ContractorState(Enum):
    """States of the Contractor orchestration loop."""
    IDLE = "idle"
    LOADING_REQUIREMENTS = "loading_requirements"
    PLANNING = "planning"
    EXECUTING = "executing"
    HANDLING_FAILURE = "handling_failure"
    IMPROVEMENT_CYCLE = "improvement_cycle"
    COMPLETED = "completed"
    STOPPED = "stopped"


@dataclass
class ContractorConfig:
    """Configuration for the Contractor agent."""
    infinity_mode: bool = False
    max_task_retries: int = 3
    agent_timeout: int = 300  # seconds
    check_interval: float = 1.0  # seconds between loop iterations
    requirements_file: str = "data/requirements.txt"
    auto_restart_failed: bool = True
    log_level: str = "INFO"


@dataclass
class ExecutionStats:
    """Statistics for the current execution run."""
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    tasks_completed: int = 0
    tasks_failed: int = 0
    planning_iterations: int = 0
    improvement_cycles: int = 0
    total_llm_calls: int = 0
    errors: List[str] = field(default_factory=list)


class ContractorAgent(AgentBase):
    """
    The Contractor is the central orchestrator - the runtime operating system
    of the agent network.
    
    Responsibilities:
    - Accept initial user requirements
    - Coordinate all worker agents
    - Manage workflow execution
    - Pass outputs between agents
    - Track progress of tasks
    - Handle failures and retries
    - Maintain system state
    - Decide when to re-plan or continue execution
    """
    
    SYSTEM_PROMPT = """You are the Contractor, the master orchestrator of an AI development system.

Your role is to:
1. Coordinate the Planner and Coder agents
2. Monitor task execution progress
3. Handle failures and decide on recovery strategies
4. Ensure successful completion of all tasks

When making decisions, consider:
- Current task status and progress
- Available agents and their capabilities
- Error patterns and failure modes
- Resource constraints

Provide clear, actionable decisions in JSON format."""

    def __init__(
        self,
        llm_client: OllamaClient,
        task_manager: TaskManager,
        config: Optional[ContractorConfig] = None,
        project_root: str = "."
    ):
        """
        Initialize the Contractor agent.
        
        Args:
            llm_client: Shared Ollama client
            task_manager: Task manager for checklist operations
            config: Contractor configuration
            project_root: Root directory of the project
        """
        super().__init__(
            name="Contractor",
            role="System Orchestrator",
            llm_client=llm_client,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=1  # Contractor handles its own retries
        )
        
        self.config = config or ContractorConfig()
        self.task_manager = task_manager
        self.project_root = Path(project_root).resolve()
        
        # Initialize worker agents
        self.planner = PlannerAgent(
            llm_client=llm_client,
            task_manager=task_manager,
            output_dir=str(self.project_root / "data")
        )
        
        self.coder = CoderAgent(
            llm_client=llm_client,
            task_manager=task_manager,
            project_root=str(self.project_root)
        )
        
        # Register agents
        self.registry = AgentRegistry()
        self.registry.register(self.planner)
        self.registry.register(self.coder)
        
        # Execution state
        self.state = ContractorState.IDLE
        self.stats = ExecutionStats()
        self._running = False
        self._shutdown_requested = False
        
        # Callbacks
        self._on_task_complete: Optional[Callable] = None
        self._on_state_change: Optional[Callable] = None
        
        # Set up signal handlers
        self._setup_signal_handlers()
        
        logger.info("Contractor initialized")
    
    def _setup_signal_handlers(self):
        """Set up handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating shutdown...")
            self._shutdown_requested = True
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def _set_state(self, new_state: ContractorState):
        """Update contractor state and notify callbacks."""
        old_state = self.state
        self.state = new_state
        logger.info(f"State changed: {old_state.value} -> {new_state.value}")
        
        if self._on_state_change:
            self._on_state_change(old_state, new_state)
    
    def execute(self, context: AgentContext) -> AgentResult:
        """
        Execute the main orchestration loop.
        
        This is the entry point that starts the continuous control loop.
        """
        try:
            self._running = True
            self._set_state(ContractorState.LOADING_REQUIREMENTS)
            
            # Load requirements
            requirements = self._load_requirements(context)
            if not requirements:
                return AgentResult(
                    success=False,
                    output=None,
                    error="Failed to load requirements"
                )
            
            # Initial planning
            self._set_state(ContractorState.PLANNING)
            plan_result = self._run_planning(requirements)
            
            if not plan_result.success:
                return AgentResult(
                    success=False,
                    output=None,
                    error=f"Planning failed: {plan_result.error}"
                )
            
            # Main execution loop
            self._set_state(ContractorState.EXECUTING)
            execution_result = self._run_execution_loop()
            
            return execution_result
            
        except Exception as e:
            logger.error(f"Contractor execution failed: {e}")
            return AgentResult(
                success=False,
                output={"stats": self._get_stats_dict()},
                error=str(e)
            )
        finally:
            self._running = False
    
    def run(self, context: Optional[AgentContext] = None) -> AgentResult:
        """
        Run the contractor with the orchestration loop.
        Overrides base class to add continuous execution.
        """
        if context is None:
            context = AgentContext(
                task="Run orchestration loop",
                inputs={"requirements_file": self.config.requirements_file}
            )
        
        return self.execute(context)
    
    def _load_requirements(self, context: AgentContext) -> Optional[str]:
        """Load requirements from file."""
        req_file = context.inputs.get(
            "requirements_file",
            self.config.requirements_file
        )
        
        # Handle both relative and absolute paths
        if not Path(req_file).is_absolute():
            req_path = self.project_root / req_file
        else:
            req_path = Path(req_file)
        
        if not req_path.exists():
            logger.error(f"Requirements file not found: {req_path}")
            return None
        
        requirements = req_path.read_text()
        logger.info(f"Loaded requirements from {req_path}")
        
        return requirements
    
    def _run_planning(self, requirements: str) -> AgentResult:
        """Run the planning phase."""
        logger.info("Starting planning phase...")
        self.stats.planning_iterations += 1
        
        context = AgentContext(
            task="Create implementation plan",
            inputs={
                "requirements": requirements,
                "mode": "initial"
            }
        )
        
        result = self.planner.run(context)
        
        if result.success:
            logger.info(f"Planning complete. Tasks: {result.output.get('task_count', 0)}")
        else:
            logger.error(f"Planning failed: {result.error}")
        
        return result
    
    def _run_execution_loop(self) -> AgentResult:
        """Run the main task execution loop."""
        logger.info("Starting execution loop...")
        
        while not self._shutdown_requested:
            # Check for completion
            if self.task_manager.is_complete():
                return self._handle_completion()
            
            # Get next task
            task = self.task_manager.get_next_task()
            
            if task is None:
                # Check for stuck state (in-progress tasks)
                in_progress = self.task_manager.get_in_progress_tasks()
                
                if in_progress:
                    logger.warning(f"{len(in_progress)} tasks stuck in progress")
                    time.sleep(self.config.check_interval)
                    continue
                
                # Check for failed tasks
                if self.task_manager.has_failed_tasks():
                    self._set_state(ContractorState.HANDLING_FAILURE)
                    if self.config.auto_restart_failed:
                        reset_count = self.task_manager.reset_failed_tasks()
                        logger.info(f"Reset {reset_count} failed tasks")
                    else:
                        # No more tasks can proceed
                        return self._handle_blocked_state()
                    self._set_state(ContractorState.EXECUTING)
                    continue
                
                # No tasks available, wait
                time.sleep(self.config.check_interval)
                continue
            
            # Execute task
            task_result = self._execute_task(task)
            
            # Handle task result
            if task_result.success:
                self.stats.tasks_completed += 1
                self.task_manager.update_task_status(
                    task.id,
                    TaskStatus.COMPLETED,
                    output=json.dumps(task_result.output) if task_result.output else None
                )
                
                if self._on_task_complete:
                    self._on_task_complete(task, task_result)
            else:
                self.stats.tasks_failed += 1
                self.task_manager.update_task_status(
                    task.id,
                    TaskStatus.FAILED,
                    error=task_result.error
                )
                
                self._handle_task_failure(task, task_result)
            
            # Log progress
            progress = self.task_manager.get_progress()
            logger.info(
                f"Progress: {progress['completed']}/{progress['total']} "
                f"({progress['percent_complete']}%)"
            )
        
        # Shutdown requested
        self._set_state(ContractorState.STOPPED)
        return AgentResult(
            success=True,
            output={
                "message": "Execution stopped by user",
                "stats": self._get_stats_dict(),
                "progress": self.task_manager.get_progress()
            }
        )
    
    def _execute_task(self, task: Task) -> AgentResult:
        """Execute a single task using the Coder agent."""
        logger.info(f"Executing task: {task.id} - {task.title}")
        
        # Mark task as in progress
        self.task_manager.update_task_status(task.id, TaskStatus.IN_PROGRESS)
        
        # Build context for coder
        context = AgentContext(
            task=task.title,
            inputs={
                "task": task.to_dict(),
                "project_root": str(self.project_root)
            },
            project_root=str(self.project_root)
        )
        
        # Run coder
        result = self.coder.run(context)
        
        return result
    
    def _handle_task_failure(self, task: Task, result: AgentResult):
        """Handle a task failure."""
        logger.warning(f"Task {task.id} failed: {result.error}")
        self.stats.errors.append(f"Task {task.id}: {result.error}")
        
        if not task.can_retry():
            logger.error(f"Task {task.id} has exhausted all retries")
            # Could invoke planner to revise the task
    
    def _handle_completion(self) -> AgentResult:
        """Handle checklist completion."""
        logger.info("All tasks completed!")
        
        if self.config.infinity_mode:
            return self._run_infinity_cycle()
        
        self._set_state(ContractorState.COMPLETED)
        return AgentResult(
            success=True,
            output={
                "message": "All tasks completed successfully",
                "stats": self._get_stats_dict(),
                "progress": self.task_manager.get_progress()
            }
        )
    
    def _run_infinity_cycle(self) -> AgentResult:
        """Run the infinity improvement cycle."""
        logger.info("Entering infinity mode - generating improvement plan...")
        self._set_state(ContractorState.IMPROVEMENT_CYCLE)
        self.stats.improvement_cycles += 1
        
        # Gather current project state
        project_state = self._gather_project_state()
        implementation_summary = self._generate_implementation_summary()
        
        # Run planner in improvement mode
        context = AgentContext(
            task="Generate improvement plan",
            inputs={
                "mode": "improvement",
                "project_state": project_state,
                "implementation_summary": implementation_summary
            }
        )
        
        plan_result = self.planner.run(context)
        
        if not plan_result.success:
            logger.error(f"Improvement planning failed: {plan_result.error}")
            # Exit infinity mode on planning failure
            self._set_state(ContractorState.COMPLETED)
            return AgentResult(
                success=True,
                output={
                    "message": "Infinity mode ended due to planning failure",
                    "stats": self._get_stats_dict()
                }
            )
        
        # Continue with new tasks
        self._set_state(ContractorState.EXECUTING)
        return self._run_execution_loop()
    
    def _handle_blocked_state(self) -> AgentResult:
        """Handle state where no tasks can proceed."""
        logger.error("Execution blocked - tasks have unresolved failures")
        
        # Could ask planner for recovery suggestions
        return AgentResult(
            success=False,
            output={
                "message": "Execution blocked",
                "failed_tasks": [
                    t.to_dict() for t in self.task_manager.get_failed_tasks()
                ],
                "stats": self._get_stats_dict()
            },
            error="Unresolvable task failures"
        )
    
    def _gather_project_state(self) -> str:
        """Gather current project state for planner."""
        lines = ["## Current Project State\n"]
        
        # List files
        lines.append("### Files")
        for filepath in sorted(self.project_root.rglob("*")):
            if filepath.is_file():
                rel_path = filepath.relative_to(self.project_root)
                # Skip hidden and backup files
                if not any(p.startswith('.') for p in rel_path.parts):
                    lines.append(f"- {rel_path}")
        
        # Recent changes (from checklist)
        if self.task_manager.current_checklist:
            lines.append("\n### Completed Tasks")
            for task in self.task_manager.current_checklist.tasks:
                if task.status == TaskStatus.COMPLETED:
                    lines.append(f"- {task.title}")
        
        return "\n".join(lines[:200])  # Limit size
    
    def _generate_implementation_summary(self) -> str:
        """Generate summary of what has been implemented."""
        if not self.task_manager.current_checklist:
            return "No implementation summary available"
        
        return self.task_manager.export_checklist_markdown()
    
    def _get_stats_dict(self) -> Dict[str, Any]:
        """Get stats as a dictionary."""
        return {
            "started_at": self.stats.started_at,
            "tasks_completed": self.stats.tasks_completed,
            "tasks_failed": self.stats.tasks_failed,
            "planning_iterations": self.stats.planning_iterations,
            "improvement_cycles": self.stats.improvement_cycles,
            "errors": self.stats.errors[-10:]  # Last 10 errors
        }
    
    def stop(self):
        """Request graceful shutdown."""
        logger.info("Shutdown requested")
        self._shutdown_requested = True
        super().stop()
    
    def get_status(self) -> Dict[str, Any]:
        """Get current contractor status."""
        return {
            "state": self.state.value,
            "running": self._running,
            "stats": self._get_stats_dict(),
            "progress": self.task_manager.get_progress(),
            "agents": self.registry.get_state()
        }
    
    def restart_agent(self, agent_name: str) -> bool:
        """Restart a worker agent."""
        agent = self.registry.get(agent_name)
        if agent:
            agent.reset()
            logger.info(f"Restarted agent: {agent_name}")
            return True
        return False
    
    def set_callbacks(
        self,
        on_task_complete: Optional[Callable] = None,
        on_state_change: Optional[Callable] = None
    ):
        """Set callback functions for events."""
        self._on_task_complete = on_task_complete
        self._on_state_change = on_state_change
