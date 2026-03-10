"""
Planner Agent - Translates requirements into structured technical plans.
Generates implementation checklists that serve as the source of truth for execution.
"""

import json
import logging
import re
from typing import Optional, Dict, Any, List
from pathlib import Path

from core.agent_base import AgentBase, AgentContext, AgentResult
from core.llm_client import OllamaClient
from core.task_manager import TaskManager, Task, TaskPriority


logger = logging.getLogger(__name__)


class PlannerAgent(AgentBase):
    """
    The Planner Agent is responsible for:
    - Analyzing user requirements
    - Creating technical architecture plans
    - Generating ordered task checklists
    - Identifying dependencies between tasks
    - Suggesting files/modules to create or modify
    """
    
    SYSTEM_PROMPT = """You are the Planner Agent, an expert software architect and project planner.

Your role is to analyze requirements and create DETAILED, COMPLETE, and ACTIONABLE implementation plans.

CRITICAL RULES:
1. Each task must produce COMPLETE, RUNNABLE code - no partial implementations
2. Every Python file MUST include `if __name__ == '__main__':` entry point where applicable
3. Tasks must have SPECIFIC, TESTABLE acceptance criteria that can be verified by running the code
4. The FINAL task must ALWAYS be a "Verification & Testing" task that runs the application
5. Never assume dependencies are installed - always include setup tasks

When given requirements, you must produce:
1. A technical architecture overview
2. An ordered list of implementation tasks
3. Dependencies between tasks
4. Files and modules to create or modify

IMPORTANT: Your output must be valid JSON following this exact structure:

{
    "architecture": {
        "overview": "Detailed description of the system architecture",
        "components": ["list", "of", "main", "components"],
        "technologies": ["technologies", "to", "use"],
        "file_structure": ["list", "of", "all", "files", "to", "create"]
    },
    "tasks": [
        {
            "id": "task_1",
            "title": "Short task title",
            "description": "DETAILED description including: what to implement, how it should work, what functions/classes to create, expected behavior",
            "priority": "high|medium|low",
            "dependencies": [],
            "files_to_create": ["path/to/new/file.py"],
            "files_to_modify": ["path/to/existing/file.py"],
            "acceptance_criteria": [
                "SPECIFIC criterion that can be tested, e.g., 'Running python main.py starts without errors'",
                "Functional criterion, e.g., 'Pressing arrow keys moves the snake in that direction'",
                "Include exact test commands where applicable"
            ],
            "verification_command": "python main.py OR python -c 'import module; ...' - command to verify this task works",
            "code_requirements": [
                "Must include entry point if executable",
                "Must handle errors gracefully",
                "All imports must be at top of file"
            ]
        }
    ],
    "final_verification": {
        "command": "Command to run the complete application",
        "expected_behavior": "What should happen when the app runs successfully",
        "success_indicators": ["List of things to check to confirm success"]
    },
    "notes": "Any additional notes or considerations"
}

STRICT GUIDELINES:
1. Break down work into SMALL, COMPLETE tasks - each produces working code
2. NEVER create a task that produces partial/incomplete code
3. Each task's code must be syntactically valid and runnable on its own or with its dependencies
4. Include ALL necessary imports, entry points, and boilerplate in task descriptions
5. The first task should always set up the project structure and dependencies (requirements.txt with actual pip packages)
6. Every task description must specify EXACTLY what code to write - class names, function names, method signatures
7. Include error handling requirements in each task
8. The last task must verify the ENTIRE application works end-to-end
9. For GUI/game applications: explicitly require visual elements, event handlers, and game loops will work

Always respond with ONLY valid JSON, no additional text before or after."""

    IMPROVEMENT_PROMPT = """You are the Planner Agent in improvement mode.

Analyze the current system state and suggest improvements, optimizations, or new features.

Current project structure:
{project_state}

Previous implementation summary:
{implementation_summary}

Generate a NEW set of tasks to improve the system. Focus on:
1. Code quality improvements
2. Performance optimizations
3. New features that would enhance the system
4. Better error handling
5. Documentation improvements
6. Testing coverage

Output your response as valid JSON following the standard task format."""

    def __init__(
        self,
        llm_client: OllamaClient,
        task_manager: TaskManager,
        output_dir: str = "data"
    ):
        """
        Initialize the Planner Agent.
        
        Args:
            llm_client: Ollama client for LLM calls
            task_manager: Task manager for persisting plans
            output_dir: Directory to save plan files
        """
        super().__init__(
            name="Planner",
            role="Software Architect and Project Planner",
            llm_client=llm_client,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=3
        )
        
        self.task_manager = task_manager
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def execute(self, context: AgentContext) -> AgentResult:
        """
        Execute the planning process.
        
        Context inputs:
            - requirements: The user requirements text
            - mode: "initial" or "improvement"
            - project_state: Current project state (for improvement mode)
            - feedback: Optional feedback from contractor
        """
        mode = context.inputs.get("mode", "initial")
        requirements = context.inputs.get("requirements", context.task)
        feedback = context.inputs.get("feedback", "")
        
        try:
            if mode == "improvement":
                return self._execute_improvement_planning(context)
            else:
                return self._execute_initial_planning(requirements, feedback)
                
        except Exception as e:
            logger.error(f"Planning failed: {e}")
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )
    
    def _execute_initial_planning(
        self,
        requirements: str,
        feedback: str = ""
    ) -> AgentResult:
        """Execute initial planning from requirements."""
        
        prompt = f"""Analyze the following requirements and create a detailed implementation plan:

REQUIREMENTS:
{requirements}

{"FEEDBACK/MODIFICATIONS:" + feedback if feedback else ""}

Create a comprehensive implementation plan with ordered tasks, dependencies, and file specifications.
Remember to output ONLY valid JSON."""

        self._logger.info("Generating initial implementation plan...")
        
        response = self.query_llm(prompt)
        
        # Parse the JSON response
        plan_data = self._parse_plan_response(response.content)
        
        if not plan_data:
            return AgentResult(
                success=False,
                output=None,
                error="Failed to parse plan from LLM response"
            )
        
        # Save the raw plan
        self._save_plan_file(plan_data, "project_plan.json")
        self._save_plan_markdown(plan_data, "project_plan.md")
        
        # Create checklist in task manager
        checklist = self._create_checklist_from_plan(plan_data)
        
        return AgentResult(
            success=True,
            output={
                "plan": plan_data,
                "checklist_id": checklist.id,
                "task_count": len(checklist.tasks)
            },
            metadata={
                "architecture": plan_data.get("architecture", {}),
                "plan_file": str(self.output_dir / "project_plan.json")
            }
        )
    
    def _execute_improvement_planning(self, context: AgentContext) -> AgentResult:
        """Execute improvement planning for infinity mode."""
        
        project_state = context.inputs.get("project_state", "No state available")
        implementation_summary = context.inputs.get("implementation_summary", "No summary")
        
        prompt = self.IMPROVEMENT_PROMPT.format(
            project_state=project_state,
            implementation_summary=implementation_summary
        )
        
        prompt += "\n\nGenerate improvement tasks. Output ONLY valid JSON."
        
        self._logger.info("Generating improvement plan...")
        
        response = self.query_llm(prompt)
        
        plan_data = self._parse_plan_response(response.content)
        
        if not plan_data:
            return AgentResult(
                success=False,
                output=None,
                error="Failed to parse improvement plan"
            )
        
        # Save iteration plan
        import time
        iteration_id = int(time.time())
        self._save_plan_file(plan_data, f"improvement_plan_{iteration_id}.json")
        
        # Create new checklist
        checklist = self._create_checklist_from_plan(
            plan_data,
            name=f"Improvement Iteration {iteration_id}"
        )
        
        return AgentResult(
            success=True,
            output={
                "plan": plan_data,
                "checklist_id": checklist.id,
                "task_count": len(checklist.tasks),
                "iteration": iteration_id
            }
        )
    
    def _parse_plan_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse JSON plan from LLM response."""
        try:
            # Try to extract JSON from the response
            # First, try direct parsing
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to find JSON in the response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            self._logger.error(f"Failed to parse JSON from response: {response[:500]}")
            return None
    
    def _save_plan_file(self, plan_data: Dict[str, Any], filename: str):
        """Save plan to JSON file."""
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(plan_data, f, indent=2)
        self._logger.info(f"Saved plan to {filepath}")
    
    def _save_plan_markdown(self, plan_data: Dict[str, Any], filename: str):
        """Save plan as readable markdown."""
        filepath = self.output_dir / filename
        
        lines = ["# Implementation Plan\n"]
        
        # Architecture section
        arch = plan_data.get("architecture", {})
        if arch:
            lines.append("## Architecture\n")
            lines.append(f"**Overview:** {arch.get('overview', 'N/A')}\n")
            
            if arch.get("components"):
                lines.append("### Components")
                for comp in arch["components"]:
                    lines.append(f"- {comp}")
                lines.append("")
            
            if arch.get("technologies"):
                lines.append("### Technologies")
                for tech in arch["technologies"]:
                    lines.append(f"- {tech}")
                lines.append("")
        
        # Tasks section
        lines.append("\n## Implementation Tasks\n")
        
        tasks = plan_data.get("tasks", [])
        for i, task in enumerate(tasks, 1):
            lines.append(f"### {i}. {task.get('title', 'Unnamed Task')}")
            lines.append(f"**ID:** `{task.get('id', f'task_{i}')}`\n")
            lines.append(f"**Priority:** {task.get('priority', 'medium')}\n")
            
            if task.get("description"):
                lines.append(f"**Description:** {task['description']}\n")
            
            if task.get("dependencies"):
                lines.append(f"**Dependencies:** {', '.join(task['dependencies'])}\n")
            
            if task.get("files_to_create"):
                lines.append("**Files to Create:**")
                for f in task["files_to_create"]:
                    lines.append(f"- `{f}`")
                lines.append("")
            
            if task.get("files_to_modify"):
                lines.append("**Files to Modify:**")
                for f in task["files_to_modify"]:
                    lines.append(f"- `{f}`")
                lines.append("")
            
            if task.get("acceptance_criteria"):
                lines.append("**Acceptance Criteria:**")
                for criterion in task["acceptance_criteria"]:
                    lines.append(f"- [ ] {criterion}")
                lines.append("")
            
            lines.append("---\n")
        
        # Notes
        if plan_data.get("notes"):
            lines.append("\n## Notes\n")
            lines.append(plan_data["notes"])
        
        with open(filepath, 'w') as f:
            f.write('\n'.join(lines))
        
        self._logger.info(f"Saved markdown plan to {filepath}")
    
    def _create_checklist_from_plan(
        self,
        plan_data: Dict[str, Any],
        name: Optional[str] = None
    ):
        """Create a TaskManager checklist from plan data."""
        tasks = plan_data.get("tasks", [])
        
        checklist_name = name or "Implementation Checklist"
        description = plan_data.get("architecture", {}).get("overview", "Auto-generated checklist")
        
        task_list = []
        for task_data in tasks:
            priority_str = task_data.get("priority", "medium").lower()
            priority_map = {
                "low": "low",
                "medium": "medium", 
                "high": "high",
                "critical": "critical"
            }
            
            task_list.append({
                "id": task_data.get("id", f"task_{len(task_list)+1}"),
                "title": task_data.get("title", "Unnamed"),
                "description": task_data.get("description", ""),
                "priority": priority_map.get(priority_str, "medium"),
                "dependencies": task_data.get("dependencies", []),
                "files_to_create": task_data.get("files_to_create", []),
                "files_to_modify": task_data.get("files_to_modify", []),
                "metadata": {
                    "acceptance_criteria": task_data.get("acceptance_criteria", [])
                }
            })
        
        return self.task_manager.create_checklist(
            name=checklist_name,
            description=description,
            tasks=task_list
        )
    
    def revise_plan(
        self,
        feedback: str,
        current_plan: Optional[Dict[str, Any]] = None
    ) -> AgentResult:
        """
        Revise an existing plan based on feedback.
        
        Args:
            feedback: Feedback describing what needs to change
            current_plan: The current plan to revise
        """
        context = AgentContext(
            task="Revise implementation plan",
            inputs={
                "mode": "revision",
                "feedback": feedback,
                "current_plan": json.dumps(current_plan) if current_plan else ""
            }
        )
        
        prompt = f"""Revise the following implementation plan based on the feedback:

CURRENT PLAN:
{json.dumps(current_plan, indent=2) if current_plan else "No existing plan"}

FEEDBACK:
{feedback}

Generate a revised plan that addresses the feedback. Output ONLY valid JSON."""

        response = self.query_llm(prompt)
        plan_data = self._parse_plan_response(response.content)
        
        if not plan_data:
            return AgentResult(
                success=False,
                output=None,
                error="Failed to parse revised plan"
            )
        
        self._save_plan_file(plan_data, "project_plan_revised.json")
        self._save_plan_markdown(plan_data, "project_plan_revised.md")
        
        checklist = self._create_checklist_from_plan(plan_data, "Revised Implementation")
        
        return AgentResult(
            success=True,
            output={
                "plan": plan_data,
                "checklist_id": checklist.id,
                "task_count": len(checklist.tasks)
            }
        )
