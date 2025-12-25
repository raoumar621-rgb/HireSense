
import numpy as np
from datetime import datetime
import os
import json
from io import BytesIO
from PIL import Image

# Optional import for video processing
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None

# Optional import for imageio (better video compatibility)
try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False
    imageio = None

class InterviewRecorder:
    def __init__(self, output_dir='recordings'):
        self.output_dir = output_dir
        self.video_writer = None
        self.audio_chunks = []
        self.metadata = {}
        self.session_id = None
        self.is_recording = False
        self.video_frames = []  # Store frames as bytes/images
        
        os.makedirs(output_dir, exist_ok=True)
    
    def start_recording(self, candidate_id, fps=30, frame_size=(640, 480)):
        """Start recording interview session"""
        self.session_id = f"{candidate_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.video_frames = []
        
        # Don't create video writer here - we'll create it at the end with imageio for better compatibility
        # This avoids creating corrupted files with incompatible codecs
        if CV2_AVAILABLE:
            # Just store metadata, don't create writer yet
            video_path = None  # Will be created at the end
            self.metadata = {
                'session_id': self.session_id,
                'candidate_id': candidate_id,
                'start_time': datetime.now().isoformat(),
                'video_path': video_path,
                'fps': fps,
                'frame_size': frame_size
            }
        else:
            # Store frames as images if OpenCV not available
            self.metadata = {
                'session_id': self.session_id,
                'candidate_id': candidate_id,
                'start_time': datetime.now().isoformat(),
                'video_path': None,
                'fps': fps,
                'frame_size': frame_size
            }
        
        self.is_recording = True
        return self.session_id
    
    def write_frame(self, frame_bytes):
        """Write video frame to file (accepts image bytes from Streamlit)"""
        if not self.is_recording:
            return
        
        # Store frame bytes - we'll create the video at the end using imageio for better compatibility
        if frame_bytes:
            self.video_frames.append(frame_bytes)
    
    def save_question_video(self, question_number):
        """Save video for a specific question and clear frames for next question"""
        if not self.video_frames or len(self.video_frames) == 0:
            return None
        
        video_path = None
        
        try:
            # Create video filename with question number
            video_filename = f"{self.session_id}_q{question_number}.mp4"
            video_path = os.path.join(self.output_dir, video_filename)
            
            # Try imageio first
            if IMAGEIO_AVAILABLE:
                fps = self.metadata.get('fps', 10)  # Lower fps for question videos
                
                frames = []
                for frame_bytes in self.video_frames:
                    try:
                        img = Image.open(BytesIO(frame_bytes))
                        img_array = np.array(img)
                        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
                            img_array = img_array[:, :, :3]
                        frames.append(img_array)
                    except:
                        continue
                
                if len(frames) > 0:
                    imageio.mimwrite(
                        video_path, 
                        frames, 
                        fps=fps,
                        codec='libx264',
                        quality=7,
                        ffmpeg_params=['-pix_fmt', 'yuv420p', '-preset', 'fast']
                    )
            
            # Fallback to OpenCV
            elif CV2_AVAILABLE and len(self.video_frames) > 0:
                first_frame = Image.open(BytesIO(self.video_frames[0]))
                frame_size = first_frame.size
                fps = 10
                
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                video_path = os.path.join(self.output_dir, f"{self.session_id}_q{question_number}.avi")
                video_writer = cv2.VideoWriter(video_path, fourcc, fps, frame_size)
                
                if video_writer.isOpened():
                    for frame_bytes in self.video_frames:
                        try:
                            img = Image.open(BytesIO(frame_bytes))
                            img_array = np.array(img)
                            if len(img_array.shape) == 3:
                                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                                video_writer.write(img_bgr)
                        except:
                            continue
                    video_writer.release()
            
            # Verify video was created
            if video_path and os.path.exists(video_path) and os.path.getsize(video_path) > 1024:
                # Clear frames for next question
                self.video_frames = []
                return video_path
            else:
                # Save as images if video creation failed
                frames_dir = os.path.join(self.output_dir, f"{self.session_id}_q{question_number}_frames")
                os.makedirs(frames_dir, exist_ok=True)
                for idx, frame_bytes in enumerate(self.video_frames):
                    frame_path = os.path.join(frames_dir, f"frame_{idx:04d}.jpg")
                    with open(frame_path, 'wb') as f:
                        f.write(frame_bytes)
                self.video_frames = []
                return frames_dir
                
        except Exception as e:
            pass
        
        # Clear frames even if saving failed
        self.video_frames = []
        return video_path
    
    def add_audio_chunk(self, audio_data):
        """Add audio chunk to recording"""
        if self.is_recording:
            self.audio_chunks.append(audio_data)
    
    def stop_recording(self, interview_metrics=None):
        """Stop recording and save metadata"""
        # Release video writer if it exists
        if self.video_writer and CV2_AVAILABLE:
            self.video_writer.release()
            self.video_writer = None
        
        # Always try to create video from stored frames if we have any
        video_path = self.metadata.get('video_path')
        
        # Check if existing video is valid
        if video_path and os.path.exists(video_path):
            file_size = os.path.getsize(video_path)
            if file_size < 1024:  # Less than 1KB is likely corrupted
                video_path = None  # Force recreation
        
        if not video_path or not os.path.exists(video_path):
            if self.video_frames and len(self.video_frames) > 0:
                # Try imageio first (best compatibility with Windows Media Player)
                try:
                    self._create_video_with_imageio()
                except Exception as e:
                    # If imageio fails, try OpenCV
                    if CV2_AVAILABLE:
                        try:
                            # Get frame size from first frame
                            first_frame = Image.open(BytesIO(self.video_frames[0]))
                            frame_size = first_frame.size
                            fps = self.metadata.get('fps', 30)
                            
                            # Try different codecs for Windows compatibility
                            video_writer = None
                            codecs_to_try = [
                                ('XVID', '.avi'),
                                ('MJPG', '.avi'),
                                ('H264', '.mp4'),
                            ]
                            
                            for codec, ext in codecs_to_try:
                                try:
                                    test_path = os.path.join(self.output_dir, f"{self.session_id}{ext}")
                                    fourcc = cv2.VideoWriter_fourcc(*codec)
                                    test_writer = cv2.VideoWriter(test_path, fourcc, fps, frame_size)
                                    if test_writer.isOpened():
                                        video_writer = test_writer
                                        video_path = test_path
                                        break
                                    else:
                                        test_writer.release()
                                except:
                                    continue
                            
                            if video_writer:
                                # Write all frames
                                for frame_bytes in self.video_frames:
                                    try:
                                        img = Image.open(BytesIO(frame_bytes))
                                        img_array = np.array(img)
                                        if len(img_array.shape) == 3:
                                            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                                            video_writer.write(img_bgr)
                                    except Exception as e:
                                        continue
                                
                                video_writer.release()
                                
                                # Verify video file is valid
                                if os.path.exists(video_path) and os.path.getsize(video_path) > 1024:
                                    self.metadata['video_path'] = video_path
                                else:
                                    # File too small or invalid, try imageio again
                                    if os.path.exists(video_path):
                                        os.remove(video_path)
                                    self._create_video_with_imageio()
                        except Exception as e:
                            # OpenCV failed, try imageio
                            self._create_video_with_imageio()
                    else:
                        # OpenCV not available, imageio already tried
                        pass
                
                # Final fallback: save as images if video creation completely failed
                if not self.metadata.get('video_path'):
                    self._save_frames_as_images()
    
    def _create_video_with_imageio(self):
        """Create video using imageio (better Windows Media Player compatibility)"""
        if not IMAGEIO_AVAILABLE or not self.video_frames or len(self.video_frames) == 0:
            return
        
        try:
            video_path = os.path.join(self.output_dir, f"{self.session_id}.mp4")
            
            # Remove existing file if it exists
            if os.path.exists(video_path):
                try:
                    os.remove(video_path)
                except:
                    pass
            
            # Get frame size and fps
            first_frame = Image.open(BytesIO(self.video_frames[0]))
            fps = self.metadata.get('fps', 30)
            
            # Convert frames to numpy arrays
            frames = []
            for frame_bytes in self.video_frames:
                try:
                    img = Image.open(BytesIO(frame_bytes))
                    img_array = np.array(img)
                    # Ensure RGB format
                    if len(img_array.shape) == 3 and img_array.shape[2] == 4:
                        # Convert RGBA to RGB
                        img_array = img_array[:, :, :3]
                    frames.append(img_array)
                except Exception as e:
                    continue
            
            if len(frames) > 0:
                # Use imageio to write video with libx264 codec
                # yuv420p pixel format is required for maximum compatibility
                # preset='medium' balances quality and compatibility
                imageio.mimwrite(
                    video_path, 
                    frames, 
                    fps=fps, 
                    codec='libx264',
                    quality=8,
                    ffmpeg_params=[
                        '-pix_fmt', 'yuv420p',  # Required for compatibility
                        '-preset', 'medium',     # Balance between speed and compression
                        '-crf', '23',           # Constant rate factor (lower = better quality)
                        '-movflags', '+faststart'  # Enable fast start for web playback
                    ]
                )
                
                # Verify the video file was created and is valid
                if os.path.exists(video_path):
                    file_size = os.path.getsize(video_path)
                    if file_size > 1024:  # At least 1KB
                        self.metadata['video_path'] = video_path
                    else:
                        # File too small, likely corrupted
                        try:
                            os.remove(video_path)
                        except:
                            pass
        except Exception as e:
            # If imageio fails, will fall back to saving as images
            pass
    
    def _save_frames_as_images(self):
        """Save video frames as individual images"""
        try:
            frames_dir = os.path.join(self.output_dir, f"{self.session_id}_frames")
            os.makedirs(frames_dir, exist_ok=True)
            for idx, frame_bytes in enumerate(self.video_frames):
                frame_path = os.path.join(frames_dir, f"frame_{idx:04d}.jpg")
                with open(frame_path, 'wb') as f:
                    f.write(frame_bytes)
            self.metadata['frames_directory'] = frames_dir
        except Exception as e:
            pass
        
        self.metadata['end_time'] = datetime.now().isoformat()
        self.metadata['total_audio_chunks'] = len(self.audio_chunks)
        self.metadata['total_frames'] = len(self.video_frames)
        
        if interview_metrics:
            self.metadata['metrics'] = interview_metrics
        
        # Save metadata
        metadata_path = os.path.join(self.output_dir, f"{self.session_id}_metadata.json")
        try:
            with open(metadata_path, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            pass
        
        self.is_recording = False
        
        return {
            'session_id': self.session_id,
            'video_path': self.metadata.get('video_path'),
            'metadata_path': metadata_path
        }
    
    def get_recording_info(self):
        """Get current recording information"""
        return {
            'is_recording': self.is_recording,
            'session_id': self.session_id,
            'metadata': self.metadata
        }
