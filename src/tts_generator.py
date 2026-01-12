"""
Text-to-Speech module for video narration.

Supports multiple TTS backends:
- Gemini TTS (gemini-2.5-flash-preview-tts, gemini-2.5-pro-preview-tts)
- Edge TTS (free, high quality Microsoft voices)

Gemini TTS Available Voices:
Aoede, Charon, Fenrir, Kore, Puck, Zephyr, Orbit, Nova, Vega, Lyra
"""

import os
import asyncio
import logging
import base64
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass


@dataclass
class AudioSegment:
    """Represents a generated audio segment."""
    text: str
    file_path: Path
    duration: float  # in seconds


class TTSGenerator:
    """
    Generates voice narration from text using TTS services.
    
    Primary: Gemini 2.5 TTS (via Gemini API)
    Fallback: Edge TTS (free Microsoft voices)
    """
    
    # Available Gemini TTS models (January 2026)
    GEMINI_TTS_MODELS = {
        'flash': 'gemini-2.5-flash-preview-tts',  # Low latency
        'pro': 'gemini-2.5-pro-preview-tts',       # Higher quality
    }
    
    # Available Gemini TTS voices
    GEMINI_VOICES = [
        'Aoede', 'Charon', 'Fenrir', 'Kore', 'Puck',
        'Zephyr', 'Orbit', 'Nova', 'Vega', 'Lyra'
    ]
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize the TTS generator.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # TTS settings
        self.tts_config = config.get('tts', {})
        self.use_gemini_tts = self.tts_config.get('use_gemini_tts', False)
        
        # Output directory
        output_config = config.get('output', {})
        self.temp_dir = Path(output_config.get('temp_directory', 'temp'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize the appropriate TTS engine
        if self.use_gemini_tts:
            self._init_gemini_tts()
        else:
            self._init_edge_tts()
    
    def _init_gemini_tts(self):
        """Initialize Gemini TTS."""
        try:
            from google import genai
            from google.genai import types
            
            api_key = self.config.get('api', {}).get('gemini_api_key')
            if not api_key:
                raise ValueError("Gemini API key not found")
            
            self.client = genai.Client(api_key=api_key)
            self.genai_types = types
            self.tts_engine = 'gemini'
            
            gemini_config = self.tts_config.get('gemini_tts', {})
            model_choice = gemini_config.get('model', 'flash')
            
            if model_choice in self.GEMINI_TTS_MODELS:
                self.model = self.GEMINI_TTS_MODELS[model_choice]
            else:
                self.model = model_choice
            
            self.voice = gemini_config.get('voice', 'Kore')
            if self.voice not in self.GEMINI_VOICES:
                self.logger.warning(f"Voice '{self.voice}' not in known voices, using anyway")
            
            self.style_prompt = gemini_config.get('style_prompt', 
                'Speak in a clear, engaging, professional voice suitable for educational videos.')
            
            self.logger.info(f"Using Gemini TTS: {self.model} with voice {self.voice}")
            
        except Exception as e:
            self.logger.warning(f"Gemini TTS init failed: {e}, falling back to Edge TTS")
            self._init_edge_tts()
    
    def _init_edge_tts(self):
        """Initialize Edge TTS (free fallback)."""
        self.tts_engine = 'edge'
        edge_config = self.tts_config.get('edge_tts', {})
        self.voice = edge_config.get('voice', 'en-US-GuyNeural')
        self.rate = edge_config.get('rate', '+0%')
        self.pitch = edge_config.get('pitch', '+0Hz')
        self.logger.info(f"Using Edge TTS with voice: {self.voice}")
    
    def generate_audio(self, text: str, output_path: Path, mood: str = 'neutral') -> AudioSegment:
        """
        Generate audio from text.
        
        Args:
            text: Text to convert to speech
            output_path: Path for output audio file
            mood: Audio mood (excited, serious, calm, neutral)
            
        Returns:
            AudioSegment with file path and duration
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if self.tts_engine == 'gemini':
            return self._generate_gemini_tts(text, output_path, mood)
        else:
            return self._generate_edge_tts(text, output_path, mood)
    
    def _generate_gemini_tts(self, text: str, output_path: Path, mood: str = 'neutral') -> AudioSegment:
        """Generate audio using Gemini TTS."""
        try:
            # Adjust prompt based on mood
            mood_prompt = self.style_prompt
            if mood == 'excited':
                mood_prompt = "Speak in an energetic, fast-paced, and enthusiastic voice."
            elif mood == 'serious':
                mood_prompt = "Speak in a deep, slow, and serious tone suitable for dramatic moments."
            elif mood == 'calm':
                mood_prompt = "Speak in a soft, soothing, and relaxed voice."
                
            # Construct the prompt with style instructions
            prompt = f"{mood_prompt}\n\nText to speak:\n{text}"
            
            # Configure speech generation
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self.genai_types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=self.genai_types.SpeechConfig(
                        voice_config=self.genai_types.VoiceConfig(
                            prebuilt_voice_config=self.genai_types.PrebuiltVoiceConfig(
                                voice_name=self.voice
                            )
                        )
                    )
                )
            )
            
            # Extract audio from response
            audio_saved = False
            
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'content') and candidate.content:
                    for part in candidate.content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data:
                            audio_data = part.inline_data.data
                            mime_type = getattr(part.inline_data, 'mime_type', 'audio/mp3')
                            
                            # Decode if base64 string
                            if isinstance(audio_data, str):
                                audio_bytes = base64.b64decode(audio_data)
                            else:
                                audio_bytes = audio_data
                            
                            # Determine file extension from mime type
                            if 'wav' in mime_type:
                                output_path = output_path.with_suffix('.wav')
                            elif 'ogg' in mime_type:
                                output_path = output_path.with_suffix('.ogg')
                            else:
                                output_path = output_path.with_suffix('.mp3')
                            
                            with open(output_path, 'wb') as f:
                                f.write(audio_bytes)
                            
                            audio_saved = True
                            break
            
            if not audio_saved:
                raise ValueError("No audio data in Gemini TTS response")
            
            duration = self._get_audio_duration(output_path)
            self.logger.debug(f"Generated audio: {output_path.name} ({duration:.1f}s)")
            
            return AudioSegment(text=text, file_path=output_path, duration=duration)
            
        except Exception as e:
            self.logger.warning(f"Gemini TTS failed: {e}, falling back to Edge TTS")
            return self._generate_edge_tts(text, output_path)
    
    def _generate_edge_tts(self, text: str, output_path: Path, mood: str = 'neutral') -> AudioSegment:
        """Generate audio using Edge TTS (free)."""
        try:
            import edge_tts
        except ImportError:
            raise ImportError("edge-tts not installed. Run: pip install edge-tts")
        
        output_path = output_path.with_suffix('.mp3')
        
        # Adjust settings based on mood
        rate = self.rate
        pitch = self.pitch
        
        if mood == 'excited':
            rate = '+10%'
            pitch = '+2Hz'
        elif mood == 'serious':
            rate = '-5%'
            pitch = '-2Hz'
        elif mood == 'calm':
            rate = '-5%'
            pitch = '-0Hz'
            
        async def _generate():
            communicate = edge_tts.Communicate(
                text=text,
                voice=self.voice,
                rate=rate,
                pitch=pitch
            )
            await communicate.save(str(output_path))
        
        # Run async function
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        if loop.is_running():
            # If we're already in an async context, create a new loop
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, _generate())
                future.result()
        else:
            loop.run_until_complete(_generate())
        
        duration = self._get_audio_duration(output_path)
        self.logger.debug(f"Generated audio: {output_path.name} ({duration:.1f}s)")
        
        return AudioSegment(text=text, file_path=output_path, duration=duration)
    
    def _get_audio_duration(self, audio_path: Path) -> float:
        """Get duration of an audio file in seconds."""
        try:
            from pydub import AudioSegment as PydubSegment
            audio = PydubSegment.from_file(str(audio_path))
            return len(audio) / 1000.0
        except ImportError:
            self.logger.warning("pydub not available, estimating duration from file size")
            # Rough estimate: ~16KB per second for MP3 at 128kbps
            file_size = audio_path.stat().st_size
            return file_size / 16000
        except Exception as e:
            self.logger.warning(f"Could not determine audio duration: {e}")
            # Estimate based on text length (roughly 150 WPM)
            return 5.0
    
    def generate_all_scenes(self, scenes: List[Dict[str, Any]], 
                           output_prefix: str = "scene") -> List[AudioSegment]:
        """
        Generate audio for all scenes.
        
        Args:
            scenes: List of scene dictionaries with 'voiceover' key
            output_prefix: Prefix for output files
            
        Returns:
            List of AudioSegment objects
        """
        audio_segments = []
        total_duration = 0
        
        engine_name = "Gemini" if self.tts_engine == 'gemini' else "Edge"
        self.logger.info(f"Generating audio for {len(scenes)} scenes using {engine_name} TTS...")
        
        for i, scene in enumerate(scenes, 1):
            # Handle both dict and object scenes
            if hasattr(scene, 'voiceover'):
                voiceover = scene.voiceover
                mood = getattr(scene, 'audio_mood', 'neutral')
            else:
                voiceover = scene.get('voiceover', scene.get('voiceover_text', ''))
                mood = scene.get('audio_mood', 'neutral')
            
            if not voiceover:
                self.logger.warning(f"Scene {i} has no voiceover text")
                continue
            
            output_path = self.temp_dir / f"{output_prefix}_{i:03d}.mp3"
            
            try:
                segment = self.generate_audio(voiceover, output_path, mood=mood)
                audio_segments.append(segment)
                total_duration += segment.duration
                
                self.logger.info(f"  Scene {i}/{len(scenes)}: {segment.duration:.1f}s")
                
            except Exception as e:
                self.logger.error(f"Failed to generate audio for scene {i}: {e}")
                raise
        
        self.logger.info(f"Total audio duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")
        
        return audio_segments
    
    def concatenate_audio(self, segments: List[AudioSegment], 
                         output_path: Path,
                         crossfade_ms: int = 0) -> Path:
        """
        Concatenate multiple audio segments into one file.
        
        Args:
            segments: List of AudioSegment objects
            output_path: Output file path
            crossfade_ms: Crossfade duration in milliseconds
            
        Returns:
            Path to concatenated audio file
        """
        try:
            from pydub import AudioSegment as PydubSegment
        except ImportError:
            raise ImportError("pydub not installed. Run: pip install pydub")
        
        if not segments:
            raise ValueError("No audio segments to concatenate")
        
        combined = PydubSegment.from_file(str(segments[0].file_path))
        
        for segment in segments[1:]:
            audio = PydubSegment.from_file(str(segment.file_path))
            if crossfade_ms > 0:
                combined = combined.append(audio, crossfade=crossfade_ms)
            else:
                combined = combined + audio
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.export(str(output_path), format="mp3")
        
        self.logger.info(f"Concatenated audio saved: {output_path}")
        
        return output_path
    
    @staticmethod
    def list_edge_voices(language_filter: str = 'en-') -> List[str]:
        """List available Edge TTS voices."""
        try:
            import edge_tts
            
            async def _get_voices():
                return await edge_tts.list_voices()
            
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            voices = loop.run_until_complete(_get_voices())
            
            filtered_voices = [
                v for v in voices 
                if v['Locale'].startswith(language_filter)
            ]
            
            return [
                f"{v['ShortName']} ({v['Gender']}, {v['Locale']})"
                for v in filtered_voices
            ]
        except ImportError:
            return ["edge-tts not installed"]
        except Exception as e:
            return [f"Error listing voices: {e}"]
    
    @staticmethod
    def list_gemini_voices() -> List[str]:
        """List available Gemini TTS voices."""
        return TTSGenerator.GEMINI_VOICES.copy()


if __name__ == "__main__":
    # Test the TTS generator
    print("=" * 60)
    print("TTS Generator Test")
    print("=" * 60)
    
    print("\nAvailable Gemini TTS voices:")
    for voice in TTSGenerator.list_gemini_voices():
        print(f"  - {voice}")
    
    print("\nAvailable Edge TTS voices (English, first 10):")
    for voice in TTSGenerator.list_edge_voices()[:10]:
        print(f"  - {voice}")
    
    # Test with Edge TTS (free, always available)
    print("\n" + "=" * 60)
    print("Testing Edge TTS (free)")
    print("=" * 60)
    
    config = {
        'tts': {
            'use_gemini_tts': False,  # Use Edge TTS for testing
            'edge_tts': {
                'voice': 'en-US-GuyNeural',
                'rate': '+0%',
            }
        },
        'output': {'temp_directory': 'temp'}
    }
    
    logging.basicConfig(level=logging.INFO)
    generator = TTSGenerator(config)
    
    test_text = "Hello! This is a test of the text to speech system. It sounds quite natural, doesn't it?"
    
    output_path = Path('temp/test_audio.mp3')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    segment = generator.generate_audio(test_text, output_path)
    
    print(f"\n✓ Generated: {segment.file_path}")
    print(f"  Duration: {segment.duration:.1f} seconds")
    print(f"  File size: {segment.file_path.stat().st_size / 1024:.1f} KB")
