"""
Video Assembly module using MoviePy 2.0.

Assembles final video from images and audio with:
- Ken Burns effect (zoom/pan)
- Crossfade transitions
- Audio synchronization
- H.264 output encoding

IMPORTANT: Uses MoviePy 2.0+ syntax (NOT moviepy.editor which is deprecated).
"""

import logging
import random
from pathlib import Path
from typing import Dict, Any, Optional, List

# MoviePy 2.0 imports - NOT from moviepy.editor!
from moviepy import (
    ImageClip,
    AudioFileClip,
    CompositeVideoClip,
    concatenate_videoclips,
    vfx
)
from PIL import Image
import numpy as np
from tqdm import tqdm


class VideoAssembler:
    """
    Assembles video from images and audio using MoviePy 2.0.
    
    Features:
    - Ken Burns effect (zoom/pan animation)
    - Crossfade transitions between scenes
    - Audio synchronization
    - Resolution scaling
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize the video assembler.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        # Video settings
        video_config = config.get('video', {})
        
        resolution = video_config.get('resolution', {})
        self.width = resolution.get('width', 1920)
        self.height = resolution.get('height', 1080)
        
        self.fps = video_config.get('fps', 30)
        
        # Transition settings
        transitions = video_config.get('transitions', {})
        self.transitions_enabled = transitions.get('enabled', True)
        self.transition_type = transitions.get('type', 'crossfade')
        self.transition_duration = transitions.get('duration', 0.5)
        
        # Ken Burns settings
        ken_burns = video_config.get('ken_burns', {})
        self.ken_burns_enabled = ken_burns.get('enabled', True)
        self.ken_burns_zoom = ken_burns.get('zoom_ratio', 1.1)
        self.ken_burns_direction = ken_burns.get('direction', 'random')
        
        # Output settings
        output_settings = video_config.get('output', {})
        self.codec = output_settings.get('codec', 'libx264')
        self.audio_codec = output_settings.get('audio_codec', 'aac')
        self.bitrate = output_settings.get('bitrate', '8000k')
        self.preset = output_settings.get('preset', 'medium')
        
        # Output directory
        output_config = config.get('output', {})
        self.output_dir = Path(output_config.get('directory', 'output'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"VideoAssembler initialized: {self.width}x{self.height}@{self.fps}fps")
    
    def _resize_image(self, image_path: Path) -> np.ndarray:
        """
        Resize image to target resolution using cover mode.
        
        Args:
            image_path: Path to source image
            
        Returns:
            Numpy array of resized image
        """
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Calculate scaling to cover the target area
        img_ratio = img.width / img.height
        target_ratio = self.width / self.height
        
        if img_ratio > target_ratio:
            # Image is wider - scale by height and crop width
            new_height = self.height
            new_width = int(new_height * img_ratio)
        else:
            # Image is taller - scale by width and crop height
            new_width = self.width
            new_height = int(new_width / img_ratio)
        
        # Resize
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Center crop to target size
        left = (new_width - self.width) // 2
        top = (new_height - self.height) // 2
        img = img.crop((left, top, left + self.width, top + self.height))
        
        return np.array(img)
    
    def _apply_ken_burns(self, clip: ImageClip, duration: float) -> ImageClip:
        """
        Apply Ken Burns effect (zoom/pan) to an image clip.
        
        Args:
            clip: Source ImageClip
            duration: Clip duration in seconds
            
        Returns:
            ImageClip with Ken Burns effect
        """
        if not self.ken_burns_enabled:
            return clip
        
        zoom_ratio = self.ken_burns_zoom
        
        # Determine direction
        if self.ken_burns_direction == 'random':
            direction = random.choice(['in', 'out'])
        else:
            direction = self.ken_burns_direction
        
        def make_frame(get_frame, t):
            """Create frame with zoom effect."""
            frame = get_frame(t)
            
            # Calculate zoom factor based on time
            progress = t / duration
            
            if direction == 'in':
                # Zoom in: start at 1.0, end at zoom_ratio
                current_zoom = 1.0 + (zoom_ratio - 1.0) * progress
            else:
                # Zoom out: start at zoom_ratio, end at 1.0
                current_zoom = zoom_ratio - (zoom_ratio - 1.0) * progress
            
            # Get frame dimensions
            h, w = frame.shape[:2]
            
            # Calculate crop area
            crop_w = int(w / current_zoom)
            crop_h = int(h / current_zoom)
            
            # Center the crop
            x1 = (w - crop_w) // 2
            y1 = (h - crop_h) // 2
            x2 = x1 + crop_w
            y2 = y1 + crop_h
            
            # Crop and resize back to original
            cropped = frame[y1:y2, x1:x2]
            
            # Resize back to target dimensions
            img = Image.fromarray(cropped)
            img = img.resize((self.width, self.height), Image.Resampling.LANCZOS)
            
            return np.array(img)
        
        return clip.transform(make_frame)
    
    def _create_scene_clip(self, image_path: Path, audio_path: Path, 
                          fallback_duration: float = 5.0) -> ImageClip:
        """
        Create a video clip for a single scene.
        
        Args:
            image_path: Path to image file
            audio_path: Path to audio file
            fallback_duration: Duration if audio can't be read
            
        Returns:
            ImageClip with audio
        """
        # Load and resize image
        image_array = self._resize_image(image_path)
        
        # Load audio to get duration
        try:
            audio = AudioFileClip(str(audio_path))
            duration = audio.duration
        except Exception as e:
            self.logger.warning(f"Could not load audio {audio_path}: {e}")
            duration = fallback_duration
            audio = None
        
        # Create image clip
        clip = ImageClip(image_array, duration=duration)
        
        # Apply Ken Burns effect
        if self.ken_burns_enabled:
            clip = self._apply_ken_burns(clip, duration)
        
        # Attach audio
        if audio:
            clip = clip.with_audio(audio)
        
        return clip
    
    def assemble_video(self, scenes: List[Dict[str, Any]], 
                      output_filename: str) -> Path:
        """
        Assemble final video from scene data.
        
        Args:
            scenes: List of scene dictionaries with 'image_file' and 'audio_file' keys
            output_filename: Output filename (without extension)
            
        Returns:
            Path to output video file
        """
        self.logger.info(f"Assembling video from {len(scenes)} scenes...")
        
        if not scenes:
            raise ValueError("No scenes provided")
        
        clips = []
        total_duration = 0
        
        # Use tqdm for progress bar
        pbar = tqdm(enumerate(scenes, 1), total=len(scenes), unit="scene", desc="Assembling Video")
        
        for i, scene in pbar:
            self.logger.debug(f"Processing scene {i}/{len(scenes)}")
            pbar.set_postfix({"status": f"Scene {i}"})
            
            # Get file paths
            image_file = scene.get('image_file')
            audio_file = scene.get('audio_file')
            fallback_duration = scene.get('duration', 5.0)
            
            if not image_file or not Path(image_file).exists():
                self.logger.warning(f"Scene {i}: Image not found, skipping")
                continue
            
            if not audio_file or not Path(audio_file).exists():
                self.logger.warning(f"Scene {i}: Audio not found, using fallback duration")
            
            try:
                clip = self._create_scene_clip(
                    Path(image_file),
                    Path(audio_file) if audio_file else None,
                    fallback_duration
                )
                clips.append(clip)
                total_duration += clip.duration
                
                self.logger.debug(f"  Scene {i}: {clip.duration:.1f}s")
                
            except Exception as e:
                self.logger.error(f"Failed to create clip for scene {i}: {e}")
                continue
        
        if not clips:
            raise ValueError("No valid clips created")
        
        self.logger.info(f"Total duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")
        
        # Concatenate clips with transitions
        if self.transitions_enabled and self.transition_type == 'crossfade' and len(clips) > 1:
            self.logger.info(f"Applying {self.transition_duration}s crossfade transitions...")
            # MoviePy 2.0: use method='compose' and padding for crossfade
            final_clip = concatenate_videoclips(
                clips,
                method='compose',
                padding=-self.transition_duration  # Negative padding for crossfade
            )
        else:
            final_clip = concatenate_videoclips(clips, method='compose')
        
        # Set FPS
        final_clip = final_clip.with_fps(self.fps)
        
        # Prepare output path
        output_path = self.output_dir / f"{output_filename}.mp4"
        
        self.logger.info(f"Rendering video to {output_path}...")
        
        # Write video file
        final_clip.write_videofile(
            str(output_path),
            codec=self.codec,
            audio_codec=self.audio_codec,
            bitrate=self.bitrate,
            preset=self.preset,
            fps=self.fps,
            threads=4,
            logger=None  # Suppress MoviePy progress bar
        )
        
        # Clean up
        final_clip.close()
        for clip in clips:
            clip.close()
        
        self.logger.info(f"✓ Video saved: {output_path}")
        self.logger.info(f"  Size: {output_path.stat().st_size / (1024*1024):.1f} MB")
        
        return output_path
    
    def create_preview(self, scenes: List[Dict[str, Any]], 
                      output_filename: str,
                      max_scenes: int = 3) -> Path:
        """
        Create a short preview video with first few scenes.
        
        Args:
            scenes: Full scene list
            output_filename: Output filename
            max_scenes: Maximum scenes to include
            
        Returns:
            Path to preview video
        """
        preview_scenes = scenes[:max_scenes]
        preview_filename = f"{output_filename}_preview"
        
        self.logger.info(f"Creating preview with {len(preview_scenes)} scenes...")
        
        return self.assemble_video(preview_scenes, preview_filename)


if __name__ == "__main__":
    import tempfile
    import numpy as np
    from PIL import Image
    
    print("=" * 60)
    print("Video Assembler Test (MoviePy 2.0)")
    print("=" * 60)
    
    # Create test images
    print("\nCreating test content...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Create test images
        test_scenes = []
        for i in range(3):
            # Create colored image
            color = [(255, 0, 0), (0, 255, 0), (0, 0, 255)][i]
            img = Image.new('RGB', (1920, 1080), color)
            img_path = temp_path / f"test_{i}.png"
            img.save(img_path)
            
            test_scenes.append({
                'image_file': str(img_path),
                'audio_file': None,  # No audio for test
                'duration': 2.0
            })
        
        # Test config
        config = {
            'video': {
                'resolution': {'width': 1280, 'height': 720},
                'fps': 24,
                'ken_burns': {'enabled': True, 'zoom_ratio': 1.1},
                'transitions': {'enabled': True, 'duration': 0.5},
                'output': {'codec': 'libx264', 'preset': 'ultrafast'}
            },
            'output': {'directory': str(temp_path)}
        }
        
        logging.basicConfig(level=logging.INFO)
        assembler = VideoAssembler(config)
        
        print("\nAssembling test video...")
        try:
            output = assembler.assemble_video(test_scenes, "test_output")
            print(f"\n✓ Test video created: {output}")
        except Exception as e:
            print(f"\n✗ Test failed: {e}")
            print("\nNote: This test requires MoviePy 2.0+ and FFmpeg to be installed.")
