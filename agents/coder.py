"""
Coder Agent - Implements tasks from the checklist.
Generates code, creates/modifies files, and reports completion status.
"""

import json
import logging
import os
import re
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime

from core.agent_base import AgentBase, AgentContext, AgentResult
from core.llm_client import OllamaClient
from core.task_manager import TaskManager, Task, TaskStatus


logger = logging.getLogger(__name__)


class CoderAgent(AgentBase):
    """
    The Coder Agent is responsible for:
    - Implementing tasks from the checklist
    - Generating code
    - Creating new files
    - Modifying existing files
    - Reporting task completion status
    """
    
    SYSTEM_PROMPT = """You are the Coder Agent, an expert software developer who writes COMPLETE, PRODUCTION-READY code.

CRITICAL RULES - NEVER VIOLATE THESE:
1. EVERY Python file that can be executed MUST have `if __name__ == '__main__':` at the end
2. NEVER write partial, skeleton, or placeholder code - write FULL implementations
3. ALL imports must be at the top of the file
4. ALL functions/methods must have complete implementations - no `pass` or `TODO` or `...`
5. Include ALL necessary error handling
6. Code must be IMMEDIATELY RUNNABLE without any modifications

When given a task, you must:
1. Analyze the requirements completely
2. Generate COMPLETE, WORKING code - not sketches or outlines
3. Include ALL necessary boilerplate, imports, and setup
4. Test mentally that the code would run without errors
5. For GUI/games: include proper event loops, rendering, and user input handling

OUTPUT FORMAT:
You must respond with valid JSON containing your implementation:

{
    "analysis": "Detailed analysis of what needs to be built",
    "files": [
        {
            "path": "relative/path/to/file.py",
            "action": "create|modify|delete",
            "content": "COMPLETE file content - no placeholders or TODOs",
            "description": "What this file does and how to run it"
        }
    ],
    "summary": "Summary of what was implemented",
    "verification": {
        "command": "Command to verify this works, e.g., python main.py",
        "expected_output": "What should happen when run"
    },
    "notes": "Any important notes about the implementation",
    "success": true
}

MANDATORY CODE REQUIREMENTS:
1. Python files:
   - All imports at top
   - Proper class/function definitions with docstrings
   - `if __name__ == '__main__':` block for executable scripts
   - Complete error handling with try/except where needed
   
2. For GUI/Game applications (Kivy, Pygame, etc.):
   - Complete window/app setup
   - Proper event binding (keyboard, mouse, touch)
   - Game loop or update cycle must be implemented
   - Visual rendering must be complete (not just labels)
   - All game mechanics must work (movement, collision, scoring)

3. For Web applications:
   - Complete route handlers
   - Proper request/response handling
   - Error pages and validation

4. requirements.txt:
   - List ONLY valid pip package names
   - One package per line
   - No descriptions, just package names

NEVER DO THESE:
- Never write `# TODO: implement this`
- Never write `pass` as a placeholder
- Never write `...` as implementation
- Never say "implementation left as exercise"
- Never create files without complete content
- Never assume the user will finish the code

Always respond with ONLY valid JSON."""

    def __init__(
        self,
        llm_client: OllamaClient,
        task_manager: TaskManager,
        project_root: str = ".",
        workspace_dir: str = "workspace",
        safe_mode: bool = True
    ):
        """
        Initialize the Coder Agent.
        
        Args:
            llm_client: Ollama client for LLM calls
            task_manager: Task manager for updating task status
            project_root: Root directory of the Infinity system
            workspace_dir: Subdirectory where generated projects go (isolated from system files)
            safe_mode: If True, preview changes before applying
        """
        super().__init__(
            name="Coder",
            role="Software Developer and Code Generator",
            llm_client=llm_client,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=3
        )
        
        self.task_manager = task_manager
        self.system_root = Path(project_root).resolve()  # Infinity system directory
        self.workspace_dir = self.system_root / workspace_dir  # Where projects are created
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = self.workspace_dir  # Coder writes to workspace only
        self.safe_mode = safe_mode
        self.backup_dir = self.workspace_dir / ".backups"
        
    def execute(self, context: AgentContext) -> AgentResult:
        """
        Execute a coding task.
        
        Context inputs:
            - task: The Task object to implement
            - existing_code: Optional dict of existing file contents
            - additional_context: Additional context about the project
        """
        task_data = context.inputs.get("task")
        
        if not task_data:
            return AgentResult(
                success=False,
                output=None,
                error="No task provided"
            )
        
        # Convert dict to Task if necessary
        if isinstance(task_data, dict):
            from core.task_manager import Task
            task = Task.from_dict(task_data)
        else:
            task = task_data
        
        try:
            return self._implement_task(task, context)
        except Exception as e:
            logger.error(f"Task implementation failed: {e}")
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )
    
    def _implement_task(self, task: Task, context: AgentContext) -> AgentResult:
        """Implement a single task."""
        self._logger.info(f"Implementing task: {task.title}")
        
        # Check for retry context
        retry_attempt = context.inputs.get("retry_attempt", 0)
        previous_error = context.inputs.get("previous_error", "")
        retry_instructions = context.inputs.get("retry_instructions", "")
        existing_files = context.inputs.get("existing_files", {})
        
        if retry_attempt > 0:
            self._logger.info(f"Retry attempt {retry_attempt} - Previous error: {previous_error[:100]}...")
        
        # Gather context
        existing_code = self._gather_existing_code(task, context)
        # Merge in existing files from retry context
        if existing_files:
            existing_code.update(existing_files)
        project_structure = self._get_project_structure()
        
        # Build prompt with retry context
        prompt = self._build_implementation_prompt(
            task, 
            existing_code, 
            project_structure,
            retry_attempt=retry_attempt,
            previous_error=previous_error,
            retry_instructions=retry_instructions
        )
        
        # Query LLM
        response = self.query_llm(prompt)
        
        # Parse response
        implementation = self._parse_implementation_response(response.content)
        
        if not implementation:
            return AgentResult(
                success=False,
                output=None,
                error="Failed to parse implementation from LLM response"
            )
        
        if not implementation.get("success", False):
            return AgentResult(
                success=False,
                output=implementation,
                error=implementation.get("notes", "Implementation failed")
            )
        
        # Apply file changes
        applied_files = []
        errors = []
        
        for file_spec in implementation.get("files", []):
            try:
                result = self._apply_file_change(file_spec)
                applied_files.append(result)
            except Exception as e:
                errors.append(f"Failed to apply {file_spec.get('path')}: {e}")
        
        if errors:
            return AgentResult(
                success=False,
                output={
                    "implementation": implementation,
                    "applied_files": applied_files,
                    "errors": errors
                },
                error="; ".join(errors)
            )
        
        return AgentResult(
            success=True,
            output={
                "implementation": implementation,
                "applied_files": applied_files,
                "summary": implementation.get("summary", "Task completed")
            },
            metadata={
                "task_id": task.id,
                "files_changed": len(applied_files)
            }
        )
    
    def _gather_existing_code(
        self,
        task: Task,
        context: AgentContext
    ) -> Dict[str, str]:
        """Gather existing code relevant to the task."""
        existing_code = {}
        
        # Get files that need to be modified
        files_to_check = task.files_to_modify.copy()
        
        # Also check dependencies if any related files exist
        for filepath in files_to_check:
            full_path = self.project_root / filepath
            if full_path.exists():
                try:
                    existing_code[filepath] = full_path.read_text()
                except Exception as e:
                    self._logger.warning(f"Could not read {filepath}: {e}")
        
        # Add any existing code from context
        if context.inputs.get("existing_code"):
            existing_code.update(context.inputs["existing_code"])
        
        return existing_code
    
    def _get_project_structure(self, max_depth: int = 3) -> str:
        """Get a text representation of the project structure."""
        lines = []
        
        def walk_dir(path: Path, prefix: str = "", depth: int = 0):
            if depth > max_depth:
                return
            
            try:
                entries = sorted(path.iterdir())
            except PermissionError:
                return
            
            # Filter out common non-essential directories
            skip_dirs = {'.git', '__pycache__', 'node_modules', '.venv', 'venv', '.backups'}
            
            dirs = []
            files = []
            
            for entry in entries:
                if entry.name.startswith('.') and entry.name not in ['.env']:
                    continue
                if entry.name in skip_dirs:
                    continue
                    
                if entry.is_dir():
                    dirs.append(entry)
                else:
                    files.append(entry)
            
            for file in files:
                lines.append(f"{prefix}{file.name}")
            
            for i, d in enumerate(dirs):
                is_last = i == len(dirs) - 1
                lines.append(f"{prefix}{d.name}/")
                walk_dir(d, prefix + "  ", depth + 1)
        
        walk_dir(self.project_root)
        
        return "\n".join(lines[:100])  # Limit output
    
    def _build_implementation_prompt(
        self,
        task: Task,
        existing_code: Dict[str, str],
        project_structure: str,
        retry_attempt: int = 0,
        previous_error: str = "",
        retry_instructions: str = ""
    ) -> str:
        """Build the implementation prompt for the LLM."""
        prompt_parts = []
        
        # Add retry context prominently at the top if this is a retry
        if retry_attempt > 0:
            prompt_parts.append("=" * 60)
            prompt_parts.append(f"⚠️  RETRY ATTEMPT {retry_attempt} - FIX THE PREVIOUS ERROR")
            prompt_parts.append("=" * 60)
            prompt_parts.append(f"\n**PREVIOUS ERROR:**\n{previous_error}\n")
            if retry_instructions:
                prompt_parts.append(f"**FIX INSTRUCTIONS:**\n{retry_instructions}\n")
            prompt_parts.append("=" * 60 + "\n")
        
        prompt_parts.extend([
            f"## Task to Implement\n",
            f"**ID:** {task.id}",
            f"**Title:** {task.title}",
            f"**Description:** {task.description}",
        ])
        
        if task.files_to_create:
            prompt_parts.append(f"\n**Files to Create:** {', '.join(task.files_to_create)}")
        
        if task.files_to_modify:
            prompt_parts.append(f"**Files to Modify:** {', '.join(task.files_to_modify)}")
        
        if task.metadata.get("acceptance_criteria"):
            prompt_parts.append("\n**Acceptance Criteria:**")
            for criterion in task.metadata["acceptance_criteria"]:
                prompt_parts.append(f"- {criterion}")
        
        prompt_parts.append(f"\n## Project Structure\n```\n{project_structure}\n```")
        
        if existing_code:
            prompt_parts.append("\n## Existing Code\n")
            for filepath, content in existing_code.items():
                prompt_parts.append(f"### {filepath}\n```\n{content}\n```\n")
        
        # Add instructions (more emphatic if retry)
        if retry_attempt > 0:
            prompt_parts.append("""
## CRITICAL INSTRUCTIONS FOR RETRY
1. Fix the error mentioned above
2. Respond with ONLY valid JSON - no markdown, no explanations
3. Start your response with { and end with }
4. Ensure all code is complete and functional
5. Include the "verification" field with a command to test the code

Respond with ONLY valid JSON. No other text.""")
        else:
            prompt_parts.append("""
## Instructions
Implement the task completely. Generate all necessary code.
If creating new files, provide the complete file content.
If modifying files, provide the complete new file content.

Respond with valid JSON as specified in your system prompt.""")
        
        return "\n".join(prompt_parts)
    
    def _parse_implementation_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse JSON implementation from LLM response."""
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            self._logger.error(f"Failed to parse implementation JSON")
            return None
    
    def _apply_file_change(self, file_spec: Dict[str, Any]) -> Dict[str, Any]:
        """Apply a file change (create, modify, or delete)."""
        path = file_spec.get("path")
        action = file_spec.get("action", "create")
        content = file_spec.get("content", "")
        
        if not path:
            raise ValueError("No file path specified")
        
        # Security check: ensure we're not modifying protected system files
        if self._is_protected_path(path):
            raise ValueError(f"BLOCKED: Cannot modify protected system file: {path}")
        
        # All files go into workspace directory, not system root
        full_path = self.workspace_dir / path
        
        result = {
            "path": path,
            "action": action,
            "status": "pending"
        }
        
        if action == "delete":
            if full_path.exists():
                self._backup_file(full_path)
                full_path.unlink()
                result["status"] = "deleted"
            else:
                result["status"] = "skipped (not found)"
        
        elif action in ("create", "modify"):
            # Create parent directories if needed
            full_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Backup existing file
            if full_path.exists() and action == "modify":
                self._backup_file(full_path)
            
            # Write content
            full_path.write_text(content)
            result["status"] = "created" if action == "create" else "modified"
            result["size"] = len(content)
        
        self._logger.info(f"File {action}: {path} - {result['status']}")
        
        return result
    
    def _backup_file(self, filepath: Path):
        """Create a backup of a file before modifying."""
        if not filepath.exists():
            return
        
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{filepath.name}.{timestamp}.bak"
        backup_path = self.backup_dir / backup_name
        
        import shutil
        shutil.copy2(filepath, backup_path)
        self._logger.debug(f"Backed up {filepath} to {backup_path}")
    
    def _is_protected_path(self, path: str) -> bool:
        """
        Check if a path attempts to escape the workspace sandbox.
        
        Since all files are written to workspace/, we only need to block:
        - Path traversal attempts (..)
        - Absolute paths (/)
        
        Files like main.py, config.py etc. are allowed because they'll 
        become workspace/main.py, not overwrite system files.
        """
        # Normalize the path
        normalized = Path(path).as_posix()
        
        # Block path traversal attempts (trying to escape workspace)
        if ".." in normalized:
            self._logger.warning(f"Blocked path traversal attempt: {path}")
            return True
        
        # Block absolute paths
        if normalized.startswith("/"):
            self._logger.warning(f"Blocked absolute path: {path}")
            return True
        
        # Verify the resolved path is still within workspace
        try:
            resolved = (self.workspace_dir / path).resolve()
            if not str(resolved).startswith(str(self.workspace_dir.resolve())):
                self._logger.warning(f"Path escapes workspace: {path}")
                return True
        except Exception as e:
            self._logger.warning(f"Invalid path {path}: {e}")
            return True
        
        return False
    
    def read_file(self, filepath: str) -> Optional[str]:
        """Read a file from the project."""
        full_path = self.project_root / filepath
        if full_path.exists():
            return full_path.read_text()
        return None
    
    def list_files(self, directory: str = ".") -> List[str]:
        """List files in a directory."""
        dir_path = self.project_root / directory
        if not dir_path.exists():
            return []
        
        files = []
        for item in dir_path.rglob("*"):
            if item.is_file():
                files.append(str(item.relative_to(self.project_root)))
        return files
    
    def preview_changes(self, file_spec: Dict[str, Any]) -> str:
        """Generate a preview of changes without applying them."""
        path = file_spec.get("path")
        action = file_spec.get("action")
        content = file_spec.get("content", "")
        
        full_path = self.project_root / path
        
        lines = [f"=== Preview: {action.upper()} {path} ===\n"]
        
        if action == "create":
            lines.append("--- NEW FILE ---")
            lines.append(content[:2000])  # Truncate for preview
            if len(content) > 2000:
                lines.append(f"\n... ({len(content) - 2000} more characters)")
        
        elif action == "modify":
            if full_path.exists():
                old_content = full_path.read_text()
                lines.append("--- CURRENT ---")
                lines.append(old_content[:1000])
                lines.append("\n--- NEW ---")
                lines.append(content[:1000])
            else:
                lines.append("File does not exist, will create")
                lines.append(content[:2000])
        
        elif action == "delete":
            lines.append("File will be deleted")
            if full_path.exists():
                lines.append(f"Current size: {full_path.stat().st_size} bytes")
        
        return "\n".join(lines)


class CodeValidator:
    """Utility class for validating generated code."""
    
    @staticmethod
    def validate_python(code: str) -> Tuple[bool, Optional[str]]:
        """Validate Python code syntax."""
        try:
            compile(code, '<string>', 'exec')
            return True, None
        except SyntaxError as e:
            return False, f"Syntax error at line {e.lineno}: {e.msg}"
    
    @staticmethod
    def validate_json(code: str) -> Tuple[bool, Optional[str]]:
        """Validate JSON syntax."""
        try:
            json.loads(code)
            return True, None
        except json.JSONDecodeError as e:
            return False, f"JSON error: {e.msg}"
    
    @staticmethod
    def validate_file(filepath: str, content: str) -> Tuple[bool, Optional[str]]:
        """Validate file content based on extension."""
        ext = Path(filepath).suffix.lower()
        
        validators = {
            '.py': CodeValidator.validate_python,
            '.json': CodeValidator.validate_json,
        }
        
        if ext in validators:
            return validators[ext](content)
        
        return True, None  # No validator for this type
