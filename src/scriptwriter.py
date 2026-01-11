"""
Script generation module for YouTube videos.

Generates structured video scripts with scene breakdowns,
voiceover text, and image prompts using Gemini.
"""

import re
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

from google import genai
from google.genai import types


@dataclass
class Scene:
    """Represents a single scene in the video."""
    number: int
    title: str
    voiceover: str
    image_prompt: str
    duration_estimate: float = 0.0  # in seconds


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
    Generates video scripts from research content.
    
    Creates structured scripts with scene breakdowns including
    voiceover text and image generation prompts.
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
        self.model = script_config.get('model', 'gemini-2.5-flash')
        self.temperature = script_config.get('temperature', 0.7)
        self.max_output_tokens = script_config.get('max_output_tokens', 4000)
        self.words_per_minute = script_config.get('words_per_minute', 150)
        self.target_duration = script_config.get('target_duration_minutes', 10)
        self.style = script_config.get('style', 'educational')
        self.tone = script_config.get('tone', 'friendly')
        
        # Load script prompt template
        self.prompt_template = self._load_prompt_template()
        
        self.logger.info(f"ScriptWriter initialized with model: {self.model}")
    
    def _load_prompt_template(self) -> str:
        """Load the script prompt template."""
        prompt_path = Path(__file__).parent.parent / "prompts" / "script_prompt.txt"
        
        if prompt_path.exists():
            return prompt_path.read_text()
        
        # Default template
        return """You are a professional YouTube scriptwriter. Create an engaging video script based on the research provided.

RESEARCH CONTENT:
{research}

REQUIREMENTS:
- Target duration: {duration} minutes (approximately {word_count} words)
- Style: {style}
- Tone: {tone}

OUTPUT FORMAT:
Create a script with multiple scenes. Each scene MUST follow this EXACT format:

[SCENE 1: TITLE HERE]
[IMAGE PROMPT: Detailed description for AI image generation, include style, mood, colors, composition]
VOICEOVER: "The exact text to be spoken by the narrator. Make it engaging and conversational."

[SCENE 2: TITLE HERE]
[IMAGE PROMPT: Another detailed image description]
VOICEOVER: "Continue the narrative here..."

(Continue for all scenes)

GUIDELINES:
1. Start with a hook that grabs attention in the first 10 seconds
2. Include 10-15 scenes for a {duration}-minute video
3. Each voiceover should be 2-4 sentences (30-60 words)
4. Image prompts should be detailed enough for AI image generation
5. End with a call to action (like, subscribe, comment)
6. Maintain consistent pacing throughout
7. Use transitions between topics

Create the complete script now:"""
    
    def generate_script(self, research_content: str, topic: str) -> VideoScript:
        """
        Generate a video script from research content.
        
        Args:
            research_content: Research text to base script on
            topic: Video topic for context
            
        Returns:
            VideoScript with parsed scenes
        """
        self.logger.info(f"Generating script for: {topic}")
        
        # Calculate target word count
        target_words = int(self.target_duration * self.words_per_minute)
        
        # Prepare the prompt
        prompt = self.prompt_template.format(
            research=research_content,
            duration=self.target_duration,
            word_count=target_words,
            style=self.style,
            tone=self.tone
        )
        
        try:
            # Generate script
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                )
            )
            
            # Extract raw script
            raw_script = self._extract_content(response)
            
            # Parse into scenes
            scenes = self._parse_scenes(raw_script)
            
            # Calculate totals
            total_words = sum(len(s.voiceover.split()) for s in scenes)
            estimated_duration = total_words / self.words_per_minute * 60  # in seconds
            
            # Generate title
            title = self._generate_title(topic, scenes)
            
            script = VideoScript(
                topic=topic,
                title=title,
                scenes=scenes,
                total_word_count=total_words,
                estimated_duration=estimated_duration,
                raw_script=raw_script
            )
            
            self.logger.info(
                f"Script generated: {len(scenes)} scenes, "
                f"{total_words} words, ~{estimated_duration/60:.1f} min"
            )
            
            return script
            
        except Exception as e:
            self.logger.error(f"Script generation failed: {str(e)}")
            raise
    
    def _extract_content(self, response) -> str:
        """Extract text content from Gemini response."""
        if hasattr(response, 'text'):
            return response.text
        
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, 'content') and candidate.content:
                parts = []
                for part in candidate.content.parts:
                    if hasattr(part, 'text') and part.text:
                        parts.append(part.text)
                return '\n'.join(parts)
        
        return ""
    
    def _parse_scenes(self, raw_script: str) -> List[Scene]:
        """
        Parse raw script text into Scene objects.
        
        Args:
            raw_script: Raw script text from LLM
            
        Returns:
            List of Scene objects
        """
        scenes = []
        
        # Pattern to match scene blocks
        scene_pattern = r'\[SCENE\s*(\d+):\s*([^\]]+)\]'
        image_pattern = r'\[IMAGE PROMPT:\s*([^\]]+)\]'
        voiceover_pattern = r'VOICEOVER:\s*["\']?([^"\']+(?:["\']|$))'
        
        # Split by scene markers
        scene_blocks = re.split(r'(?=\[SCENE\s*\d+:)', raw_script)
        
        for block in scene_blocks:
            if not block.strip():
                continue
            
            # Extract scene number and title
            scene_match = re.search(scene_pattern, block, re.IGNORECASE)
            if not scene_match:
                continue
            
            scene_num = int(scene_match.group(1))
            scene_title = scene_match.group(2).strip()
            
            # Extract image prompt
            image_match = re.search(image_pattern, block, re.IGNORECASE | re.DOTALL)
            image_prompt = image_match.group(1).strip() if image_match else f"Visual for {scene_title}"
            
            # Extract voiceover
            voiceover_match = re.search(voiceover_pattern, block, re.IGNORECASE | re.DOTALL)
            if voiceover_match:
                voiceover = voiceover_match.group(1).strip()
                # Clean up quotes
                voiceover = voiceover.strip('"\'')
            else:
                # Try to find any substantial text as voiceover
                remaining = re.sub(scene_pattern, '', block)
                remaining = re.sub(image_pattern, '', remaining)
                remaining = re.sub(r'VOICEOVER:', '', remaining, flags=re.IGNORECASE)
                voiceover = remaining.strip().strip('"\'')
            
            if voiceover:
                # Estimate duration based on word count
                word_count = len(voiceover.split())
                duration_estimate = word_count / self.words_per_minute * 60
                
                scenes.append(Scene(
                    number=scene_num,
                    title=scene_title,
                    voiceover=voiceover,
                    image_prompt=image_prompt,
                    duration_estimate=duration_estimate
                ))
        
        # If parsing failed, create a minimal scene
        if not scenes:
            self.logger.warning("Scene parsing failed, creating fallback scene")
            scenes.append(Scene(
                number=1,
                title="Main Content",
                voiceover=raw_script[:500] if raw_script else "Content unavailable",
                image_prompt="Professional educational video thumbnail",
                duration_estimate=30.0
            ))
        
        return scenes
    
    def _generate_title(self, topic: str, scenes: List[Scene]) -> str:
        """Generate a video title from topic and scenes."""
        # Simple title generation - could be enhanced with another LLM call
        title = topic
        
        # Capitalize appropriately
        title = ' '.join(word.capitalize() for word in title.split())
        
        return title
    
    def refine_script(self, script: VideoScript, feedback: str) -> VideoScript:
        """
        Refine an existing script based on feedback.
        
        Args:
            script: Original VideoScript
            feedback: Feedback for improvements
            
        Returns:
            Refined VideoScript
        """
        prompt = f"""Refine the following video script based on the feedback provided.

ORIGINAL SCRIPT:
{script.raw_script}

FEEDBACK:
{feedback}

Please provide the refined script in the same format:
[SCENE N: TITLE]
[IMAGE PROMPT: description]
VOICEOVER: "text"

Maintain the same structure but improve based on the feedback."""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        )
        
        raw_script = self._extract_content(response)
        scenes = self._parse_scenes(raw_script)
        
        total_words = sum(len(s.voiceover.split()) for s in scenes)
        estimated_duration = total_words / self.words_per_minute * 60
        
        return VideoScript(
            topic=script.topic,
            title=script.title,
            scenes=scenes,
            total_word_count=total_words,
            estimated_duration=estimated_duration,
            raw_script=raw_script
        )


if __name__ == "__main__":
    import os
    
    # Test the script writer
    api_key = os.environ.get('GEMINI_API_KEY')
    
    if api_key:
        config = {
            'api': {'gemini_api_key': api_key},
            'script': {
                'model': 'gemini-2.5-flash',
                'target_duration_minutes': 5,
                'temperature': 0.7,
            }
        }
        
        logging.basicConfig(level=logging.INFO)
        writer = ScriptWriter(config)
        
        # Sample research content
        research = """
        Electric vehicles (EVs) have seen tremendous growth in 2025.
        Global EV sales reached 20 million units, up 35% from 2024.
        Tesla remains the market leader, but Chinese manufacturers like BYD are gaining ground.
        Battery technology has improved, with average range now exceeding 350 miles.
        Charging infrastructure has expanded significantly, with fast chargers now common.
        Government incentives continue to drive adoption in many countries.
        """
        
        script = writer.generate_script(research, "Electric Vehicles in 2025")
        
        print(f"\n{'='*60}")
        print(f"Title: {script.title}")
        print(f"Scenes: {len(script.scenes)}")
        print(f"Duration: ~{script.estimated_duration/60:.1f} minutes")
        print(f"{'='*60}")
        
        for scene in script.scenes[:3]:
            print(f"\n[SCENE {scene.number}: {scene.title}]")
            print(f"[IMAGE: {scene.image_prompt[:50]}...]")
            print(f"VOICEOVER: {scene.voiceover[:100]}...")
    else:
        print("Set GEMINI_API_KEY environment variable to test")
