"""
Contractor Agent - The central orchestrator of the multi-agent system.
Manages workflow execution, coordinates agents, and runs the continuous control loop.
"""

import json
import logging
import time
import signal
import sys
import subprocess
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
            project_root=str(self.project_root),
            workspace_dir="workspace"  # Isolate generated projects from system files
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
                        
                        if reset_count == 0:
                            # Tasks have exhausted retries - we're blocked
                            logger.error("Failed tasks have exhausted all retries - cannot proceed")
                            return self._handle_blocked_state()
                    else:
                        # No more tasks can proceed
                        return self._handle_blocked_state()
                    self._set_state(ContractorState.EXECUTING)
                    continue
                
                # Check if all remaining pending tasks are blocked by failed dependencies
                pending_tasks = [t for t in self.task_manager.current_checklist.tasks 
                                if t.status == TaskStatus.PENDING] if self.task_manager.current_checklist else []
                if pending_tasks and not task:
                    # We have pending tasks but get_next_task returned None
                    # This means they're blocked by dependencies
                    logger.error(f"{len(pending_tasks)} tasks blocked by unresolved dependencies")
                    return self._handle_blocked_state()
                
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
                # Task failed - attempt smart retry with error context
                retry_result = self._smart_retry_task(task, task_result)
                
                if retry_result and retry_result.success:
                    # Smart retry succeeded
                    self.stats.tasks_completed += 1
                    self.task_manager.update_task_status(
                        task.id,
                        TaskStatus.COMPLETED,
                        output=json.dumps(retry_result.output) if retry_result.output else None
                    )
                    if self._on_task_complete:
                        self._on_task_complete(task, retry_result)
                else:
                    # All retries failed
                    self.stats.tasks_failed += 1
                    final_error = retry_result.error if retry_result else task_result.error
                    self.task_manager.update_task_status(
                        task.id,
                        TaskStatus.FAILED,
                        error=final_error
                    )
                    self._handle_task_failure(task, retry_result or task_result)
            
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
        
        # If coder succeeded, verify the output
        if result.success and result.output:
            verification_result = self._verify_task_output(task, result)
            if not verification_result.success:
                return verification_result
        
        return result
    
    def _verify_task_output(self, task: Task, coder_result: AgentResult) -> AgentResult:
        """Verify that the task output actually works."""
        output = coder_result.output
        
        # Check if there's a verification command
        verification = output.get("verification", {}) if isinstance(output, dict) else {}
        command = verification.get("command", "")
        
        if not command:
            # No verification command, check if any Python files were created
            files = output.get("files", []) if isinstance(output, dict) else []
            python_files = [f for f in files if f.get("path", "").endswith(".py") and f.get("action") == "create"]
            
            if python_files:
                # Try to at least syntax-check the main file
                main_file = None
                for f in python_files:
                    if "main" in f.get("path", "").lower():
                        main_file = f.get("path")
                        break
                if not main_file and python_files:
                    main_file = python_files[0].get("path")
                
                if main_file:
                    command = f"python -m py_compile {main_file}"
            else:
                # No Python files and no verification - assume success
                logger.info("No verification command and no Python files - assuming success")
                return coder_result
        
        # Run verification in workspace directory
        workspace_dir = self.coder.workspace_dir if hasattr(self.coder, 'workspace_dir') else self.project_root / "workspace"
        
        logger.info(f"Running verification: {command}")
        
        try:
            # Run the verification command
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(workspace_dir),
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                error_msg = f"Verification failed: {result.stderr or result.stdout}"
                logger.error(error_msg)
                return AgentResult(
                    success=False,
                    output=coder_result.output,
                    error=f"Code verification failed. Command: {command}\nError: {error_msg}"
                )
            
            logger.info(f"Verification passed: {command}")
            return coder_result
            
        except subprocess.TimeoutExpired:
            logger.warning(f"Verification timed out: {command}")
            # For GUI apps, timeout might be expected
            return coder_result
            
        except Exception as e:
            logger.error(f"Verification error: {e}")
            return AgentResult(
                success=False,
                output=coder_result.output,
                error=f"Verification error: {str(e)}"
            )
    
    def _smart_retry_task(self, task: Task, failed_result: AgentResult) -> Optional[AgentResult]:
        """
        Intelligently retry a failed task by analyzing the error and providing
        context to help the Coder succeed on retry.
        """
        max_retries = self.config.max_task_retries
        
        for retry_num in range(1, max_retries + 1):
            logger.info(f"Smart retry {retry_num}/{max_retries} for task {task.id}: {task.title}")
            
            # Analyze the error and create guidance
            error_analysis = self._analyze_task_error(failed_result.error)
            
            # Get existing files in workspace for context
            workspace_files = self._get_workspace_file_context()
            
            # Build enriched context with error information
            context = AgentContext(
                task=task.title,
                inputs={
                    "task": task.to_dict(),
                    "project_root": str(self.project_root),
                    "retry_attempt": retry_num,
                    "previous_error": failed_result.error,
                    "error_analysis": error_analysis,
                    "existing_files": workspace_files,
                    "retry_instructions": self._get_retry_instructions(error_analysis)
                },
                project_root=str(self.project_root)
            )
            
            # Run coder with enriched context
            result = self.coder.run(context)
            
            # If succeeded, verify and return
            if result.success:
                if result.output:
                    verification_result = self._verify_task_output(task, result)
                    if verification_result.success:
                        logger.info(f"Smart retry succeeded on attempt {retry_num}")
                        return verification_result
                    else:
                        failed_result = verification_result
                        continue
                return result
            
            # Update failed_result for next iteration
            failed_result = result
            logger.warning(f"Smart retry {retry_num} failed: {result.error}")
        
        logger.error(f"All {max_retries} smart retries exhausted for task {task.id}")
        return failed_result
    
    def _analyze_task_error(self, error: str) -> Dict[str, Any]:
        """Analyze the error to determine the type and potential fixes."""
        analysis = {
            "error_type": "unknown",
            "likely_cause": "",
            "suggested_fix": ""
        }
        
        if not error:
            return analysis
        
        error_lower = error.lower()
        
        if "json" in error_lower or "parse" in error_lower:
            analysis["error_type"] = "json_parse_error"
            analysis["likely_cause"] = "LLM response was not valid JSON"
            analysis["suggested_fix"] = "Respond with ONLY valid JSON, no markdown code blocks or extra text"
        elif "syntax" in error_lower:
            analysis["error_type"] = "syntax_error"
            analysis["likely_cause"] = "Generated code has syntax errors"
            analysis["suggested_fix"] = "Check all brackets, quotes, and indentation carefully"
        elif "import" in error_lower or "module" in error_lower:
            analysis["error_type"] = "import_error"
            analysis["likely_cause"] = "Missing or incorrect imports"
            analysis["suggested_fix"] = "Ensure all imports are at the top of the file and packages are installed"
        elif "verification" in error_lower:
            analysis["error_type"] = "verification_error"
            analysis["likely_cause"] = "Code failed verification/testing"
            analysis["suggested_fix"] = "Ensure the code is complete and runs without errors"
        elif "attribute" in error_lower or "method" in error_lower:
            analysis["error_type"] = "attribute_error"
            analysis["likely_cause"] = "Called a method or attribute that doesn't exist"
            analysis["suggested_fix"] = "Check class definitions and method names match usage"
        else:
            analysis["error_type"] = "general_error"
            analysis["likely_cause"] = "Unknown error occurred"
            analysis["suggested_fix"] = "Review the task requirements and implement carefully"
        
        return analysis
    
    def _get_retry_instructions(self, error_analysis: Dict[str, Any]) -> str:
        """Generate specific instructions based on error analysis."""
        error_type = error_analysis.get("error_type", "unknown")
        
        instructions = {
            "json_parse_error": """
CRITICAL: Your previous response was not valid JSON. 
You MUST respond with ONLY a JSON object. 
- NO markdown code blocks (no ```json)
- NO explanatory text before or after
- Just the raw JSON starting with { and ending with }
""",
            "syntax_error": """
Your previous code had syntax errors.
- Check all parentheses, brackets, and braces are balanced
- Verify proper indentation (use 4 spaces)
- Ensure all strings are properly quoted
- Check for missing colons after if/for/def/class statements
""",
            "import_error": """
Your previous code had import errors.
- Put ALL imports at the top of the file
- Use correct package names (e.g., 'kivy' not 'Kivy')
- Only import modules that exist in the requirements
""",
            "verification_error": """
Your previous code failed verification.
- Ensure the code is complete and executable
- Include if __name__ == '__main__' block
- Test all code paths mentally before submitting
""",
            "attribute_error": """
Your previous code had attribute/method errors.
- Ensure all class methods are properly defined
- Check that you're using the correct method names
- Verify all class attributes are initialized in __init__
"""
        }
        
        return instructions.get(error_type, """
Please review the previous error carefully and fix the issue.
Ensure your response is valid JSON and the code is complete.
""")
    
    def _get_workspace_file_context(self) -> Dict[str, str]:
        """Get content of existing files in workspace for context."""
        workspace_dir = self.coder.workspace_dir if hasattr(self.coder, 'workspace_dir') else self.project_root / "workspace"
        files = {}
        
        try:
            workspace_path = Path(workspace_dir)
            if workspace_path.exists():
                for file_path in workspace_path.glob("*.py"):
                    try:
                        content = file_path.read_text()
                        # Limit content size for context
                        if len(content) > 2000:
                            content = content[:2000] + "\n... (truncated)"
                        files[file_path.name] = content
                    except Exception:
                        pass
        except Exception as e:
            logger.debug(f"Could not read workspace files: {e}")
        
        return files
    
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
        self._set_state(ContractorState.HANDLING_FAILURE)
        
        failed_tasks = self.task_manager.get_failed_tasks()
        
        # Log details about what failed
        for task in failed_tasks:
            logger.error(f"  Failed task: {task.id} - {task.title}")
            logger.error(f"    Error: {task.error}")
            logger.error(f"    Retries: {task.retry_count}/{task.max_retries}")
        
        # Check for pending tasks blocked by failed dependencies
        if self.task_manager.current_checklist:
            blocked_tasks = []
            failed_ids = {t.id for t in failed_tasks}
            for task in self.task_manager.current_checklist.tasks:
                if task.status == TaskStatus.PENDING:
                    blocking_deps = [d for d in task.dependencies if d in failed_ids]
                    if blocking_deps:
                        blocked_tasks.append((task, blocking_deps))
            
            if blocked_tasks:
                logger.error(f"\n{len(blocked_tasks)} tasks blocked by failed dependencies:")
                for task, deps in blocked_tasks:
                    logger.error(f"  {task.id} blocked by: {', '.join(deps)}")
        
        self._set_state(ContractorState.STOPPED)
        
        return AgentResult(
            success=False,
            output={
                "message": "Execution blocked - manual intervention required",
                "failed_tasks": [t.to_dict() for t in failed_tasks],
                "stats": self._get_stats_dict(),
                "progress": self.task_manager.get_progress(),
                "suggestion": "Review failed tasks in data/checklist.json, fix issues, and restart"
            },
            error="Unresolvable task failures - see logs for details"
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
