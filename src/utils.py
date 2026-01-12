"""
Utility functions for the YouTube automation pipeline.

Provides:
- Configuration loading and validation
- Logging setup
- File naming utilities
- Time formatting
"""

import os
import re
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import yaml


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, looks for config/config.yaml
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        # Look for config in standard locations
        possible_paths = [
            Path("config/config.yaml"),
            Path("config.yaml"),
            Path(__file__).parent.parent / "config" / "config.yaml",
        ]
        
        for path in possible_paths:
            if path.exists():
                config_path = str(path)
                break
        else:
            raise FileNotFoundError(
                "Config file not found. Create config/config.yaml or specify path."
            )
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables
    config = _apply_env_overrides(config)
    
    # Validate required fields
    _validate_config(config)
    
    return config


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply environment variable overrides to config."""
    
    # API key from environment
    env_api_key = os.environ.get('GEMINI_API_KEY')
    if env_api_key:
        if 'api' not in config:
            config['api'] = {}
        config['api']['gemini_api_key'] = env_api_key
    
    return config


def _validate_config(config: Dict[str, Any]) -> None:
    """Validate configuration has required fields."""
    
    api_key = config.get('api', {}).get('gemini_api_key', '')
    
    if not api_key:
        raise ValueError(
            "Gemini API key not found. Set GEMINI_API_KEY environment variable "
            "or add it to config/config.yaml"
        )


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """
    Set up logging based on configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured logger instance
    """
    log_config = config.get('logging', {})
    
    level_str = log_config.get('level', 'INFO').upper()
    level = getattr(logging, level_str, logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Get root logger
    logger = logging.getLogger('youtube_automation')
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if configured)
    if log_config.get('log_to_file', False):
        log_file = log_config.get('log_file', 'logs/automation.log')
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def sanitize_filename(text: str, max_length: int = 50) -> str:
    """
    Convert text to a safe filename.
    
    Args:
        text: Input text
        max_length: Maximum filename length
        
    Returns:
        Sanitized filename string
    """
    # Remove or replace unsafe characters
    safe = re.sub(r'[^\w\s-]', '', text)
    safe = re.sub(r'[-\s]+', '_', safe)
    safe = safe.strip('_')
    
    # Truncate if needed
    if len(safe) > max_length:
        safe = safe[:max_length].rstrip('_')
    
    return safe or 'untitled'


def generate_output_filename(topic: str, config: Dict[str, Any]) -> str:
    """
    Generate output filename based on topic and config template.
    
    Args:
        topic: Video topic
        config: Configuration dictionary
        
    Returns:
        Generated filename (without extension)
    """
    output_config = config.get('output', {})
    template = output_config.get('filename_template', '{topic}_{date}')
    
    now = datetime.now()
    
    filename = template.format(
        topic=sanitize_filename(topic),
        date=now.strftime('%Y%m%d'),
        timestamp=now.strftime('%Y%m%d_%H%M%S'),
    )
    
    return filename

def get_project_directory(config: Dict[str, Any], topic: str) -> Path:
     """Return base project directory for a given run (helper for other modules)."""
     # Note: In a real run, this is handled by ensure_directories.
     # This helper is checks where it WOULD go.
     output_config = config.get('output', {})
     base_output_dir = Path(output_config.get('directory', 'projects'))
     return base_output_dir


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted string like "5:30" or "1:05:30"
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes}:{secs:02d}"


def estimate_word_count(duration_minutes: float, wpm: int = 150) -> int:
    """
    Estimate word count for a given duration.
    
    Args:
        duration_minutes: Target duration in minutes
        wpm: Words per minute speaking rate
        
    Returns:
        Estimated word count
    """
    return int(duration_minutes * wpm)


def ensure_directories(config: Dict[str, Any], topic: str = "default") -> Dict[str, Path]:
    """
    Ensure all required directories exist, creating a unique project folder.
    
    Args:
        config: Configuration dictionary
        topic: Video topic (used for project folder naming)
        
    Returns:
        Dictionary of directory paths
    """
    output_config = config.get('output', {})
    base_output_dir = Path(output_config.get('directory', 'projects'))
    
    # Create valid project name from topic and timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    project_slug = sanitize_filename(topic)
    project_dir_name = f"{project_slug}_{timestamp}"
    
    project_path = base_output_dir / project_dir_name
    
    # Define directory structure
    dirs = {
        'project': project_path,
        'output': project_path,  # Final output goes here
        'audio': project_path / 'audio',
        'images': project_path / 'images',
        'logs': Path('logs'),
        'cache': Path(config.get('advanced', {}).get('cache_directory', '.cache')),
        'temp': project_path / 'temp' # Temp files within project folder
    }
    
    for name, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
    
    return dirs


class ProgressTracker:
    """Simple progress tracking for pipeline stages."""
    
    def __init__(self, total_stages: int, logger: logging.Logger):
        self.total_stages = total_stages
        self.current_stage = 0
        self.logger = logger
    
    def start_stage(self, name: str) -> None:
        """Mark the start of a new stage."""
        self.current_stage += 1
        self.logger.info(f"[{self.current_stage}/{self.total_stages}] Starting: {name}")
    
    def complete_stage(self, name: str, details: str = "") -> None:
        """Mark a stage as complete."""
        msg = f"✓ Completed: {name}"
        if details:
            msg += f" ({details})"
        self.logger.info(msg)
    
    def fail_stage(self, name: str, error: str) -> None:
        """Mark a stage as failed."""
        self.logger.error(f"✗ Failed: {name} - {error}")


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test filename sanitization
    test_cases = [
        "Hello World!",
        "What's the Best Way to Learn AI?",
        "Test/with\\slashes",
        "   spaces   around   ",
        "A" * 100,  # Long string
    ]
    
    print("\nFilename sanitization:")
    for test in test_cases:
        print(f"  '{test[:30]}...' -> '{sanitize_filename(test)}'")
    
    # Test duration formatting
    print("\nDuration formatting:")
    for secs in [30, 90, 300, 3661]:
        print(f"  {secs}s -> {format_duration(secs)}")
    
    print("\nUtilities test complete!")
