#!/usr/bin/env python3
"""
YouTube Video Automation - Main Pipeline

Orchestrates the complete video generation pipeline:
1. Research topic using Gemini with Google Search grounding
2. Generate video script with scene breakdowns
3. Convert script to audio using TTS (Gemini or Edge TTS)
4. Generate images using Nano Banana (Gemini Image)
5. Assemble final video using MoviePy 2.0

Usage:
    python main.py --topic "Your Video Topic"
    python main.py --topic "AI in Healthcare" --duration 5
    python main.py --topic "Test" --dry-run
"""

import argparse
import json
import sys
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

# Local imports
from src.utils import (
    load_config, 
    setup_logging, 
    ensure_directories,
    generate_output_filename,
    format_duration,
    ProgressTracker
)
from src.researcher import Researcher
from src.scriptwriter import ScriptWriter
from src.tts_generator import TTSGenerator
from src.image_generator import ImageGenerator
from src.video_assembler import VideoAssembler


@dataclass
class SceneData:
    """Data for a single scene."""
    number: int
    title: str
    voiceover: str
    image_prompt: str
    visual_type: str = "illustration"
    audio_mood: str = "neutral"
    audio_file: Optional[Path] = None
    image_file: Optional[Path] = None
    duration: float = 0.0


@dataclass
class ProjectData:
    """Complete project data for a video."""
    topic: str
    title: str = ""
    research_content: str = ""
    script_raw: str = ""
    scenes: List[SceneData] = field(default_factory=list)
    total_duration: float = 0.0
    output_file: Optional[Path] = None
    created_at: str = ""


class VideoPipeline:
    """Main video generation pipeline."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the pipeline with configuration."""
        self.config = config
        self.logger = setup_logging(config)
        # Directories are now initialized per-run in run()
        self.dirs = {} 
        
        self.logger.info("Pipeline initialized")
    
    def run(self, topic: str, dry_run: bool = False) -> ProjectData:
        """
        Run the complete video generation pipeline.
        
        Args:
            topic: Video topic
            dry_run: If True, skip actual generation (for testing)
            
        Returns:
            ProjectData with all generated content
        """
        self.logger.info("=" * 60)
        self.logger.info("STARTING VIDEO GENERATION")
        self.logger.info(f"Topic: {topic}")
        self.logger.info("=" * 60)
        
        # Initialize project-specific directories
        self.dirs = ensure_directories(self.config, topic)
        self.logger.info(f"Project directory: {self.dirs['project']}")
        
        # Initialize project
        project = ProjectData(
            topic=topic,
            created_at=datetime.now().isoformat()
        )
        
        # Progress tracking
        progress = ProgressTracker(5, self.logger)
        
        try:
            # Stage 1: Research
            progress.start_stage("Research")
            if dry_run:
                project.research_content = f"[DRY RUN] Research for: {topic}"
            else:
                researcher = Researcher(self.config, self.logger)
                duration = self.config.get('script', {}).get('target_duration_minutes', 10)
                result = researcher.research(topic, duration)
                project.research_content = result.content
            progress.complete_stage("Research", f"{len(project.research_content)} chars")
            
            # Stage 2: Script Generation
            progress.start_stage("Script Generation")
            if dry_run:
                project.scenes = self._create_dummy_scenes(topic)
                project.script_raw = "[DRY RUN] Script"
            else:
                writer = ScriptWriter(self.config, self.logger)
                script = writer.generate_script(project.research_content, topic)
                project.title = script.title
                project.script_raw = script.raw_script
                project.scenes = [
                    SceneData(
                        number=s.number,
                        title=s.title,
                        voiceover=s.voiceover,
                        image_prompt=s.image_prompt,
                        visual_type=getattr(s, 'visual_type', 'illustration'),
                        audio_mood=getattr(s, 'audio_mood', 'neutral'),
                        duration=s.duration_estimate
                    )
                    for s in script.scenes
                ]
            self.logger.info(f"Parsed {len(project.scenes)} scenes from script")
            progress.complete_stage("Script Generation", f"{len(project.scenes)} scenes")
            
            # Stage 3: Audio Generation
            progress.start_stage("Audio Generation")
            if dry_run:
                self.logger.info("[DRY RUN] Skipping audio generation")
            else:
                tts = TTSGenerator(self.config, self.logger)
                audio_segments = tts.generate_all_scenes(
                    [asdict(s) for s in project.scenes]
                )
                
                # Update scenes with audio files
                for i, segment in enumerate(audio_segments):
                    if i < len(project.scenes):
                        project.scenes[i].audio_file = segment.file_path
                        project.scenes[i].duration = segment.duration
                
                project.total_duration = sum(s.duration for s in project.scenes)
            
            duration_str = format_duration(project.total_duration)
            progress.complete_stage("Audio Generation", f"{duration_str} total")
            
            # Stage 4: Image Generation
            progress.start_stage("Image Generation")
            if dry_run:
                self.logger.info("[DRY RUN] Skipping image generation")
            else:
                image_gen = ImageGenerator(self.config, self.logger)
                images = image_gen.generate_scene_images(
                    [asdict(s) for s in project.scenes]
                )
                
                # Update scenes with image files
                for i, image in enumerate(images):
                    if i < len(project.scenes):
                        project.scenes[i].image_file = image.file_path
            
            progress.complete_stage("Image Generation", f"{len(project.scenes)} images")
            
            # Stage 5: Video Assembly
            progress.start_stage("Video Assembly")
            
            # Generate output filename (needed for both dry run and real run)
            output_filename = generate_output_filename(topic, self.config)
            
            if dry_run:
                self.logger.info("[DRY RUN] Skipping video assembly")
                output_path = self.dirs['output'] / f"{output_filename}.mp4"
                self.logger.info(f"Would save to: {output_path}")
            else:
                # Prepare scene data for assembler
                assembly_scenes = []
                for scene in project.scenes:
                    assembly_scenes.append({
                        'image_file': str(scene.image_file) if scene.image_file else None,
                        'audio_file': str(scene.audio_file) if scene.audio_file else None,
                        'duration': scene.duration
                    })
                
                # Assemble video
                assembler = VideoAssembler(self.config, self.logger)
                output_path = assembler.assemble_video(assembly_scenes, output_filename)
                project.output_file = output_path
            
            progress.complete_stage("Video Assembly", f"{output_filename}.mp4")
            
            # Save metadata
            self._save_metadata(project)
            
            # Final summary
            self.logger.info("=" * 60)
            self.logger.info("VIDEO GENERATION COMPLETE!")
            self.logger.info(f"Topic: {project.topic}")
            self.logger.info(f"Scenes: {len(project.scenes)}")
            self.logger.info(f"Duration: {format_duration(project.total_duration)}")
            if project.output_file:
                self.logger.info(f"Output: {project.output_file}")
            self.logger.info("=" * 60)
            
            return project
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise
    
    def _create_dummy_scenes(self, topic: str, count: int = 4) -> List[SceneData]:
        """Create dummy scenes for dry run testing."""
        scenes = []
        for i in range(1, count + 1):
            scenes.append(SceneData(
                number=i,
                title=f"Scene {i}",
                voiceover=f"This is the voiceover for scene {i} about {topic}.",
                image_prompt=f"Visual representation of {topic}, scene {i}",
                duration=5.0
            ))
        return scenes
    
    def _save_metadata(self, project: ProjectData) -> Path:
        """Save project metadata to JSON file."""
        metadata = {
            'topic': project.topic,
            'title': project.title,
            'created_at': project.created_at,
            'total_duration': project.total_duration,
            'scene_count': len(project.scenes),
            'output_file': str(project.output_file) if project.output_file else None,
            'scenes': [
                {
                    'number': s.number,
                    'title': s.title,
                    'duration': s.duration,
                    'voiceover_preview': s.voiceover[:100] + '...' if len(s.voiceover) > 100 else s.voiceover,
                    'image_prompt_preview': s.image_prompt[:100] + '...' if len(s.image_prompt) > 100 else s.image_prompt,
                }
                for s in project.scenes
            ]
        }
        
        # Save to output directory
        metadata_path = self.dirs['output'] / f"{generate_output_filename(project.topic, self.config)}_metadata.json"
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.debug(f"Metadata saved: {metadata_path}")
        
        return metadata_path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="YouTube Video Automation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --topic "The Rise of AI in Healthcare"
  python main.py --topic "Electric Vehicles 2025" --duration 5
  python main.py --topic "Test Topic" --dry-run
  python main.py --topic "Space Exploration" --verbose
        """
    )
    
    parser.add_argument(
        '--topic', '-t',
        required=True,
        help='Video topic to generate content about'
    )
    
    parser.add_argument(
        '--duration', '-d',
        type=int,
        default=None,
        help='Target video duration in minutes (overrides config)'
    )
    
    parser.add_argument(
        '--config', '-c',
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Run without making API calls (for testing)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        # Override settings from command line
        if args.duration:
            config.setdefault('script', {})['target_duration_minutes'] = args.duration
        
        if args.verbose:
            config.setdefault('logging', {})['level'] = 'DEBUG'
        
        # Run pipeline
        pipeline = VideoPipeline(config)
        project = pipeline.run(args.topic, dry_run=args.dry_run)
        
        # Exit successfully
        sys.exit(0)
        
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
