"""
Script generation module for YouTube videos.

Generates structured video scripts with scene breakdowns,
voiceover text, and image prompts using Gemini with strict JSON output.
"""

import json
import logging
from typing import Dict, Any, Optional, List, Literal
from dataclasses import dataclass, field, asdict

from google import genai
from google.genai import types


@dataclass
class Scene:
    """Represents a single scene in the video."""
    number: int
    title: str
    voiceover: str
    image_prompt: str
    visual_type: str = "illustration"  # chart, real_photo, illustration, text_overlay
    audio_mood: str = "neutral"        # excited, serious, calm, neutral
    duration_estimate: float = 0.0     # in seconds


@dataclass
class VideoScript:
    """Complete video script with scenes."""
    topic: str
    title: str
    scenes: List[Scene] = field(default_factory=list)
    total_word_count: int = 0
    estimated_duration: float = 0.0  # in seconds
    raw_script: str = ""


class ScriptWriter:
    """
    Generates video scripts from research content using Gemini 3.0 Pro.
    
    Uses structured JSON output to ensure reliable parsing.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize the script writer.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Get API key
        api_key = config.get('api', {}).get('gemini_api_key')
        if not api_key:
            raise ValueError("Gemini API key not found in config")
        
        # Initialize client
        self.client = genai.Client(api_key=api_key)
        
        # Script settings
        script_config = config.get('script', {})
        self.logger.info(f"DEBUG: Raw script_config: {script_config}")
        # Use a high-reasoning model for the Director Agent
        self.model = script_config.get('model', 'gemini-1.5-pro') 
        self.temperature = script_config.get('temperature', 0.7)
        self.max_output_tokens = script_config.get('max_output_tokens', 8192)
        self.words_per_minute = script_config.get('words_per_minute', 150)
        self.target_duration = script_config.get('target_duration_minutes', 10)
        self.style = script_config.get('style', 'educational')
        self.tone = script_config.get('tone', 'engaging')
        
        self.logger.info(f"ScriptWriter initialized with model: {self.model}")
    
    def generate_script(self, research_content: str, topic: str) -> VideoScript:
        """
        Generate a video script from research content using JSON mode.
        """
        self.logger.info(f"Generating script for: {topic}")
        
        # Calculate target word count
        target_words = int(self.target_duration * self.words_per_minute)
        
        # Define the system instruction for the Director Agent
        system_instruction = f"""You are an expert YouTube Director and Scriptwriter.
Your goal is to create a highly engaging, viral-style video script based on the provided research.

ROLE:
- You are the "Director Agent" responsible for the vision of the video.
- You must decide the Visual Style and Audio Mood for every scene.

REQUIREMENTS:
- Target Duration: {self.target_duration} minutes (~{target_words} words).
- Style: {self.style}
- Tone: {self.tone}
- Format: JSON ONLY.

VISUAL TYPES:
- 'real_photo': Photorealistic images for real-world topics.
- 'illustration': Artistic or vector style for concepts.
- 'chart': Data visualizations for statistics.
- 'text_overlay': Key terms or quotes on screen.

AUDIO MOODS:
- 'excited': Fast, energetic (for hooks/intros).
- 'serious': Slow, deep (for sad facts/drama).
- 'calm': Neutral, explanatory (for general info).
- 'neutral': Standard narration.

STRUCTURE:
1. Hook (0-10s): Grab attention immediately.
2. Intro: Brief overview.
3. Body: Break down the topic into logical sections.
4. Conclusion: Summary and Call to Action.
"""

        prompt = f"""Create a JSON video script for the topic: "{topic}"

RESEARCH CONTENT:
{research_content}

OUTPUT SCHEMA:
Return a single JSON object with this structure:
{{
  "title": "Viral Video Title",
  "scenes": [
    {{
      "number": 1,
      "title": "Hook",
      "voiceover": "Did you know...",
      "image_prompt": "Detailed description...",
      "visual_type": "real_photo",
      "audio_mood": "excited"
    }}
  ]
}}
"""

        try:
            # Generate script with JSON enforcement
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                    response_mime_type="application/json",
                    response_schema={
                        "type": "OBJECT",
                        "properties": {
                            "title": {"type": "STRING"},
                            "scenes": {
                                "type": "ARRAY",
                                "items": {
                                    "type": "OBJECT",
                                    "properties": {
                                        "number": {"type": "INTEGER"},
                                        "title": {"type": "STRING"},
                                        "voiceover": {"type": "STRING"},
                                        "image_prompt": {"type": "STRING"},
                                        "visual_type": {
                                            "type": "STRING",
                                            "enum": ["chart", "real_photo", "illustration", "text_overlay"]
                                        },
                                        "audio_mood": {
                                            "type": "STRING",
                                            "enum": ["excited", "serious", "calm", "neutral"]
                                        }
                                    },
                                    "required": ["number", "title", "voiceover", "image_prompt", "visual_type", "audio_mood"]
                                }
                            }
                        },
                        "required": ["title", "scenes"]
                    }
                )
            )
            
            # Parse JSON response
            raw_json = response.text
            data = json.loads(raw_json)
            
            # Convert to internal objects
            scenes = []
            for item in data.get('scenes', []):
                # Calculate duration
                word_count = len(item['voiceover'].split())
                duration = word_count / self.words_per_minute * 60
                
                scenes.append(Scene(
                    number=item.get('number', len(scenes) + 1),
                    title=item.get('title', f"Scene {len(scenes) + 1}"),
                    voiceover=item.get('voiceover', ''),
                    image_prompt=item.get('image_prompt', ''),
                    visual_type=item.get('visual_type', 'illustration'),
                    audio_mood=item.get('audio_mood', 'neutral'),
                    duration_estimate=duration
                ))
            
            total_words = sum(len(s.voiceover.split()) for s in scenes)
            total_duration = sum(s.duration_estimate for s in scenes)
            
            script = VideoScript(
                topic=topic,
                title=data.get('title', topic),
                scenes=scenes,
                total_word_count=total_words,
                estimated_duration=total_duration,
                raw_script=raw_json
            )
            
            self.logger.info(
                f"Script generated: {len(scenes)} scenes, "
                f"{total_words} words, ~{total_duration/60:.1f} min"
            )
            
            return script
            
        except Exception as e:
            self.logger.error(f"Script generation failed: {str(e)}")
            raise

if __name__ == "__main__":
    # Test code
    import os
    logging.basicConfig(level=logging.INFO)
    api_key = os.environ.get('GEMINI_API_KEY')
    if api_key:
        config = {'api': {'gemini_api_key': api_key}}
        writer = ScriptWriter(config)
        script = writer.generate_script("Minimal test of JSON script generation", "Test Topic")
        print(f"Title: {script.title}")
        print(f"Scene 1 Type: {script.scenes[0].visual_type}")
