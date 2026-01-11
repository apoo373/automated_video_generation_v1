"""
YouTube Video Automation - Source Modules

This package contains all the core modules for automated video generation:
- researcher: Research topics using Gemini with Google Search grounding
- scriptwriter: Generate video scripts with scene breakdowns
- tts_generator: Text-to-speech using Gemini TTS or Edge TTS
- image_generator: Image generation using Nano Banana (Gemini Image)
- video_assembler: Video assembly using MoviePy 2.0
- utils: Utility functions and helpers
"""

from .researcher import Researcher
from .scriptwriter import ScriptWriter
from .tts_generator import TTSGenerator
from .image_generator import ImageGenerator
from .video_assembler import VideoAssembler
from .utils import load_config, setup_logging, sanitize_filename

__all__ = [
    'Researcher',
    'ScriptWriter', 
    'TTSGenerator',
    'ImageGenerator',
    'VideoAssembler',
    'load_config',
    'setup_logging',
    'sanitize_filename',
]

__version__ = '1.0.0'
