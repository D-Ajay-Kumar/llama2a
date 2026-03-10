# Workspace Directory

This directory is where all generated projects are created by the Coder Agent.

**IMPORTANT:** The Coder Agent is sandboxed to this directory and cannot modify:
- `agents/` - System agent code
- `core/` - Core modules
- `main.py` - Entry point
- `config.py` - Configuration
- Any files outside this workspace

This isolation protects the Infinity system from being accidentally overwritten by generated code.
