
import numpy as np
from datetime import datetime
import json
import os
from collections import deque
import streamlit as st

# Optional imports for video processing
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None

try:
    import mediapipe as mp
    # Check if old API is available
    if hasattr(mp, 'solutions'):
        MEDIAPIPE_AVAILABLE = True
        MEDIAPIPE_OLD_API = True
    else:
        MEDIAPIPE_AVAILABLE = True
        MEDIAPIPE_OLD_API = False
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    MEDIAPIPE_OLD_API = False
    mp = None

class InterviewConductor:
    def __init__(self):
        if not CV2_AVAILABLE or not MEDIAPIPE_AVAILABLE or not MEDIAPIPE_OLD_API:
            # Initialize without video processing capabilities
            self.mp_face_mesh = None
            self.face_mesh = None
            self.mp_drawing = None
            self.drawing_spec = None
        else:
            try:
                self.mp_face_mesh = mp.solutions.face_mesh
                self.face_mesh = self.mp_face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                self.mp_drawing = mp.solutions.drawing_utils
                self.drawing_spec = self.mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
            except AttributeError:
                # Fallback if API changed
                self.mp_face_mesh = None
                self.face_mesh = None
                self.mp_drawing = None
                self.drawing_spec = None
        
        # Eye tracking metrics
        self.gaze_history = deque(maxlen=300)  # 10 seconds at 30fps
        self.blink_count = 0
        self.attention_score = 100
        self.eye_contact_percentage = 0
        
        # Interview metrics
        self.start_time = None
        self.total_frames = 0
        self.frames_looking_away = 0
        
    def calculate_eye_aspect_ratio(self, eye_landmarks):
        """Calculate Eye Aspect Ratio for blink detection"""
        vertical_1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        vertical_2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        horizontal = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def get_gaze_direction(self, face_landmarks, frame_shape):
        """Estimate gaze direction from face landmarks"""
        h, w = frame_shape[:2]
        
        # Get key facial points
        left_eye_indices = [33, 133, 160, 159, 158, 157]
        right_eye_indices = [362, 263, 387, 386, 385, 384]
        nose_tip_index = 1
        
        left_eye = np.array([(face_landmarks.landmark[i].x * w, 
                              face_landmarks.landmark[i].y * h) 
                             for i in left_eye_indices])
        right_eye = np.array([(face_landmarks.landmark[i].x * w, 
                               face_landmarks.landmark[i].y * h) 
                              for i in right_eye_indices])
        
        left_eye_center = left_eye.mean(axis=0)
        right_eye_center = right_eye.mean(axis=0)
        eye_center = (left_eye_center + right_eye_center) / 2
        
        nose_tip = np.array([face_landmarks.landmark[nose_tip_index].x * w,
                             face_landmarks.landmark[nose_tip_index].y * h])
        
        # Calculate gaze angle
        gaze_vector = nose_tip - eye_center
        gaze_angle = np.arctan2(gaze_vector[1], gaze_vector[0])
        
        # Determine if looking at camera (front-facing)
        is_looking_at_camera = abs(gaze_angle) < 0.3  # ~17 degrees tolerance
        
        return is_looking_at_camera, gaze_angle
    
    def process_frame(self, frame):
        """Process single video frame for eye tracking and analysis"""
        if not CV2_AVAILABLE or not MEDIAPIPE_AVAILABLE or self.face_mesh is None:
            # Return dummy metrics if video processing not available
            return frame, {
                'timestamp': datetime.now().isoformat(),
                'looking_at_camera': False,
                'blink_detected': False,
                'attention_score': 100
            }
        
        self.total_frames += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'looking_at_camera': False,
            'blink_detected': False,
            'attention_score': self.attention_score
        }
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            # Draw face mesh (if available)
            if self.mp_drawing is not None and self.mp_face_mesh is not None:
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=self.drawing_spec,
                    connection_drawing_spec=self.drawing_spec
                )
            
            # Analyze gaze
            is_looking, gaze_angle = self.get_gaze_direction(face_landmarks, frame.shape)
            metrics['looking_at_camera'] = is_looking
            metrics['gaze_angle'] = float(gaze_angle)
            
            if not is_looking:
                self.frames_looking_away += 1
            
            self.gaze_history.append(1 if is_looking else 0)
            
            # Calculate eye contact percentage
            if len(self.gaze_history) > 0:
                self.eye_contact_percentage = (sum(self.gaze_history) / len(self.gaze_history)) * 100
            
            # Detect blinks using Eye Aspect Ratio
            left_eye_landmarks = np.array([
                [face_landmarks.landmark[i].x, face_landmarks.landmark[i].y] 
                for i in [33, 160, 158, 133, 153, 144]
            ])
            
            # Simplified blink detection based on eye closure
            ear = self.calculate_eye_aspect_ratio(left_eye_landmarks)
            if ear < 0.2:  # Threshold for blink
                metrics['blink_detected'] = True
                self.blink_count += 1
            
            # Update attention score
            recent_attention = sum(list(self.gaze_history)[-30:]) / min(30, len(self.gaze_history)) if len(self.gaze_history) > 0 else 1
            self.attention_score = int(recent_attention * 100)
            
        return frame, metrics
    
    def get_summary_metrics(self):
        """Get summary of interview session metrics"""
        duration = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
        
        return {
            'duration_seconds': duration,
            'total_frames': self.total_frames,
            'eye_contact_percentage': round(self.eye_contact_percentage, 2),
            'attention_score': self.attention_score,
            'blink_count': self.blink_count,
            'frames_looking_away': self.frames_looking_away,
            'distraction_rate': round((self.frames_looking_away / max(self.total_frames, 1)) * 100, 2)
        }
    
    def reset_session(self):
        """Reset session metrics"""
        self.gaze_history.clear()
        self.blink_count = 0
        self.attention_score = 100
        self.eye_contact_percentage = 0
        self.start_time = datetime.now()
        self.total_frames = 0
        self.frames_looking_away = 0
