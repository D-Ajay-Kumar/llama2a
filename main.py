#!/usr/bin/env python3
"""
Infinity - Modular Multi-Agent AI Development System

Main entry point for the system. Usage:

    python main.py [options]

Options:
    --infinity          Enable infinity mode (continuous improvement)
    --requirements      Path to requirements file
    --config            Path to config file
    --verbose           Enable verbose logging
"""

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime

from config import get_config, SystemConfig
from core.llm_client import OllamaClient
from core.task_manager import TaskManager
from agents.contractor import ContractorAgent, ContractorConfig


def setup_logging(config: SystemConfig) -> logging.Logger:
    """Set up logging configuration."""
    log_level = getattr(logging, config.log_level.upper(), logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    
    # File handler
    handlers = [console_handler]
    
    if config.log_to_file:
        log_path = Path(config.project_root) / config.log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        handlers=handlers
    )
    
    return logging.getLogger("infinity")


def print_banner():
    """Print the Infinity banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║   ██╗███╗   ██╗███████╗██╗███╗   ██╗██╗████████╗██╗   ██║ ║
    ║   ██║████╗  ██║██╔════╝██║████╗  ██║██║╚══██╔══╝╚██╗ ██╔╝ ║
    ║   ██║██╔██╗ ██║█████╗  ██║██╔██╗ ██║██║   ██║    ╚████╔╝  ║
    ║   ██║██║╚██╗██║██╔══╝  ██║██║╚██╗██║██║   ██║     ╚██╔╝   ║
    ║   ██║██║ ╚████║██║     ██║██║ ╚████║██║   ██║      ██║    ║
    ║   ╚═╝╚═╝  ╚═══╝╚═╝     ╚═╝╚═╝  ╚═══╝╚═╝   ╚═╝      ╚═╝    ║
    ║                                                           ║
    ║          Multi-Agent AI Development System                ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """
    print(banner)


def check_prerequisites(config: SystemConfig) -> bool:
    """Check that all prerequisites are met."""
    logger = logging.getLogger("infinity.startup")
    
    # Check Ollama availability
    logger.info(f"Checking Ollama connection at {config.llm.base_url}...")
    
    try:
        client = OllamaClient(
            model=config.llm.model,
            base_url=config.llm.base_url
        )
        
        if not client.is_available():
            logger.error(f"Model '{config.llm.model}' is not available on Ollama")
            logger.info("Available models:")
            for model in client.list_models():
                logger.info(f"  - {model.get('name')}")
            return False
        
        logger.info(f"✓ Ollama connected with model: {config.llm.model}")
        client.close()
        
    except Exception as e:
        logger.error(f"Failed to connect to Ollama: {e}")
        logger.info("Make sure Ollama is running: ollama serve")
        return False
    
    # Check requirements file
    req_path = Path(config.project_root) / config.requirements_file
    if not req_path.exists():
        logger.error(f"Requirements file not found: {req_path}")
        logger.info("Create a requirements.txt file with your project requirements")
        return False
    
    logger.info(f"✓ Requirements file found: {req_path}")
    
    return True


def main():
    """Main entry point."""
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Infinity - Multi-Agent AI Development System"
    )
    parser.add_argument(
        "--infinity", "-i",
        action="store_true",
        help="Enable infinity mode for continuous improvement"
    )
    parser.add_argument(
        "--requirements", "-r",
        type=str,
        help="Path to requirements file"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Path to config file"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show current status and exit"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = get_config(args.config)
    
    # Apply command line overrides
    if args.infinity:
        config.infinity = True
    if args.requirements:
        config.requirements_file = args.requirements
    if args.verbose:
        config.log_level = "DEBUG"
    
    # Setup logging
    logger = setup_logging(config)
    
    # Print banner
    print_banner()
    
    logger.info("Starting Infinity System...")
    logger.info(f"Infinity mode: {'ENABLED' if config.infinity else 'DISABLED'}")
    logger.info(f"Model: {config.llm.model}")
    
    # Check prerequisites
    if not check_prerequisites(config):
        logger.error("Prerequisites not met. Exiting.")
        sys.exit(1)
    
    # Initialize components
    logger.info("Initializing components...")
    
    llm_client = OllamaClient(
        model=config.llm.model,
        base_url=config.llm.base_url,
        timeout=config.llm.timeout,
        temperature=config.llm.temperature,
        top_p=config.llm.top_p
    )
    
    task_manager = TaskManager(
        data_dir=str(Path(config.project_root) / config.data_dir)
    )
    
    contractor_config = ContractorConfig(
        infinity_mode=config.infinity,
        max_task_retries=config.max_task_retries,
        check_interval=config.check_interval,
        requirements_file=config.requirements_file,
        auto_restart_failed=config.auto_restart_failed
    )
    
    contractor = ContractorAgent(
        llm_client=llm_client,
        task_manager=task_manager,
        config=contractor_config,
        project_root=config.project_root
    )
    
    # Status check only
    if args.status:
        status = contractor.get_status()
        print("\n=== System Status ===")
        print(f"State: {status['state']}")
        print(f"Progress: {status['progress']}")
        return
    
    # Set up progress callbacks
    def on_task_complete(task, result):
        logger.info(f"✓ Completed: {task.title}")
    
    def on_state_change(old_state, new_state):
        logger.info(f"State: {old_state.value} → {new_state.value}")
    
    contractor.set_callbacks(
        on_task_complete=on_task_complete,
        on_state_change=on_state_change
    )
    
    # Run the system
    logger.info("=" * 60)
    logger.info("Starting execution...")
    logger.info("=" * 60)
    
    try:
        result = contractor.run()
        
        if result.success:
            logger.info("=" * 60)
            logger.info("Execution completed successfully!")
            logger.info("=" * 60)
            
            if result.output:
                stats = result.output.get("stats", {})
                logger.info(f"Tasks completed: {stats.get('tasks_completed', 0)}")
                logger.info(f"Tasks failed: {stats.get('tasks_failed', 0)}")
                
                if config.infinity:
                    logger.info(f"Improvement cycles: {stats.get('improvement_cycles', 0)}")
        else:
            logger.error("=" * 60)
            logger.error(f"Execution failed: {result.error}")
            logger.error("=" * 60)
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("\nShutdown requested by user...")
        contractor.stop()
        
    finally:
        llm_client.close()
        
        # Save final state
        progress = task_manager.get_progress()
        logger.info(f"\nFinal progress: {progress}")
        
        # Export checklist for review
        markdown = task_manager.export_checklist_markdown()
        checklist_path = Path(config.project_root) / "data" / "final_checklist.md"
        checklist_path.write_text(markdown)
        logger.info(f"Saved final checklist to: {checklist_path}")


if __name__ == "__main__":
    main()
