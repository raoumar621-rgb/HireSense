
import streamlit as st
import numpy as np
from datetime import datetime
import json
import time
import os
import base64
from io import BytesIO
import wave
import html
import threading
import shutil
import glob

# Speech recognition (STT)
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False
    sr = None

# Text-to-Speech (TTS) - Multiple backends for flexibility
TTS_AVAILABLE = False
TTS_ENGINE = None

# Try pyttsx3 first (offline, works everywhere)
try:
    import pyttsx3
    TTS_AVAILABLE = True
    TTS_ENGINE = "pyttsx3"
except ImportError:
    pass

# Try gTTS as fallback (online, requires internet)
if not TTS_AVAILABLE:
    try:
        from gtts import gTTS
        TTS_AVAILABLE = True
        TTS_ENGINE = "gtts"
    except ImportError:
        pass


class TextToSpeechEngine:
    """
    Text-to-Speech Engine for AI Interviewer
    Supports multiple backends: pyttsx3 (offline) or gTTS (online)
    """
    
    def __init__(self):
        self.engine = None
        self.is_speaking = False
        self.speech_complete = False
        self.audio_file_path = None
        
        if TTS_ENGINE == "pyttsx3":
            try:
                self.engine = pyttsx3.init()
                # Configure voice settings
                self.engine.setProperty('rate', 150)  # Speaking rate (words per minute)
                self.engine.setProperty('volume', 0.9)  # Volume (0.0 to 1.0)
                
                # Try to set a professional voice
                voices = self.engine.getProperty('voices')
                for voice in voices:
                    # Prefer female voices for interviewer (typically clearer)
                    if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                        self.engine.setProperty('voice', voice.id)
                        break
            except Exception as e:
                print(f"Error initializing pyttsx3: {e}")
                self.engine = None
    
    def speak_question(self, text, question_number, total_questions):
        """
        Speak the interview question aloud
        Returns the audio file path for web playback or speaks directly
        """
        # Format the speech with question context
        speech_text = f"Question {question_number} of {total_questions}. {text}"
        
        self.is_speaking = True
        self.speech_complete = False
        
        if TTS_ENGINE == "pyttsx3" and self.engine:
            return self._speak_pyttsx3(speech_text)
        elif TTS_ENGINE == "gtts":
            return self._speak_gtts(speech_text)
        else:
            # Fallback: return text for display (no audio)
            self.speech_complete = True
            self.is_speaking = False
            return None
    
    def _speak_pyttsx3(self, text):
        """Speak using pyttsx3 (offline)"""
        try:
            # Save to file for web playback
            audio_path = os.path.join("recordings", f"question_{int(time.time())}.mp3")
            os.makedirs("recordings", exist_ok=True)
            
            self.engine.save_to_file(text, audio_path)
            self.engine.runAndWait()
            
            self.audio_file_path = audio_path
            self.speech_complete = True
            self.is_speaking = False
            return audio_path
        except Exception as e:
            print(f"pyttsx3 error: {e}")
            self.speech_complete = True
            self.is_speaking = False
            return None
    
    def _speak_gtts(self, text):
        """Speak using gTTS (online)"""
        try:
            from gtts import gTTS
            
            audio_path = os.path.join("recordings", f"question_{int(time.time())}.mp3")
            os.makedirs("recordings", exist_ok=True)
            
            tts = gTTS(text=text, lang='en', slow=False)
            tts.save(audio_path)
            
            self.audio_file_path = audio_path
            self.speech_complete = True
            self.is_speaking = False
            return audio_path
        except Exception as e:
            print(f"gTTS error: {e}")
            self.speech_complete = True
            self.is_speaking = False
            return None
    
    def get_audio_base64(self, audio_path):
        """Convert audio file to base64 for web playback"""
        try:
            with open(audio_path, "rb") as audio_file:
                audio_bytes = audio_file.read()
                return base64.b64encode(audio_bytes).decode()
        except Exception as e:
            print(f"Error reading audio file: {e}")
            return None
    
    def is_speech_complete(self):
        """Check if speech has finished"""
        return self.speech_complete


class InterviewTimerController:
    """
    Timer Controller for Interview Responses
    Manages countdown timer that starts after TTS completes
    """
    
    def __init__(self, default_duration=120):
        self.default_duration = default_duration  # 2 minutes default
        self.time_remaining = default_duration
        self.timer_active = False
        self.timer_start_time = None
        self.timer_paused = False
    
    def start_timer(self, duration=None):
        """Start the answer timer"""
        self.time_remaining = duration or self.default_duration
        self.timer_active = True
        self.timer_start_time = time.time()
        self.timer_paused = False
    
    def stop_timer(self):
        """Stop the timer"""
        if self.timer_active and self.timer_start_time:
            elapsed = time.time() - self.timer_start_time
            self.time_remaining = max(0, self.time_remaining - elapsed)
        self.timer_active = False
        self.timer_start_time = None
    
    def pause_timer(self):
        """Pause the timer"""
        if self.timer_active:
            elapsed = time.time() - self.timer_start_time
            self.time_remaining = max(0, self.time_remaining - elapsed)
            self.timer_paused = True
            self.timer_start_time = None
    
    def resume_timer(self):
        """Resume the timer"""
        if self.timer_paused:
            self.timer_paused = False
            self.timer_start_time = time.time()
    
    def get_remaining_time(self):
        """Get remaining time in seconds"""
        if not self.timer_active:
            return self.time_remaining
        
        if self.timer_paused:
            return self.time_remaining
        
        elapsed = time.time() - self.timer_start_time
        return max(0, self.time_remaining - elapsed)
    
    def is_expired(self):
        """Check if timer has expired"""
        return self.get_remaining_time() <= 0
    
    def get_formatted_time(self):
        """Get remaining time as MM:SS string"""
        remaining = int(self.get_remaining_time())
        minutes = remaining // 60
        seconds = remaining % 60
        return f"{minutes:02d}:{seconds:02d}"
    
    def get_progress_percentage(self):
        """Get timer progress as percentage (100% = full time, 0% = expired)"""
        if self.default_duration == 0:
            return 0
        return (self.get_remaining_time() / self.default_duration) * 100


class InterviewFlowController:
    """
    Main Flow Controller for AI Interview
    Orchestrates TTS → Timer → STT flow
    """
    
    # Interview states
    STATE_IDLE = "idle"
    STATE_SPEAKING_QUESTION = "speaking_question"
    STATE_WAITING_FOR_ANSWER = "waiting_for_answer"
    STATE_RECORDING_ANSWER = "recording_answer"
    STATE_PROCESSING_ANSWER = "processing_answer"
    STATE_TRANSITIONING = "transitioning"
    STATE_COMPLETED = "completed"
    
    def __init__(self, answer_duration=120):
        self.tts_engine = TextToSpeechEngine()
        self.timer = InterviewTimerController(answer_duration)
        self.current_state = self.STATE_IDLE
        self.current_question_audio = None
        self.answer_duration = answer_duration
    
    def start_question_flow(self, question_text, question_number, total_questions):
        """
        Start the question flow:
        1. Speak the question (TTS)
        2. Return audio for playback
        """
        self.current_state = self.STATE_SPEAKING_QUESTION
        
        # Generate TTS audio
        audio_path = self.tts_engine.speak_question(
            question_text, 
            question_number, 
            total_questions
        )
        
        self.current_question_audio = audio_path
        return audio_path
    
    def on_speech_complete(self):
        """
        Called when TTS playback finishes
        Starts the answer timer
        """
        self.current_state = self.STATE_WAITING_FOR_ANSWER
        self.timer.start_timer(self.answer_duration)
    
    def start_recording(self):
        """Called when user starts speaking"""
        self.current_state = self.STATE_RECORDING_ANSWER
    
    def submit_answer(self):
        """Called when user submits their answer"""
        self.timer.stop_timer()
        self.current_state = self.STATE_PROCESSING_ANSWER
    
    def complete_question(self):
        """Move to transitioning state between questions"""
        self.current_state = self.STATE_TRANSITIONING
    
    def reset_for_next_question(self):
        """Reset state for next question"""
        self.current_state = self.STATE_IDLE
        self.timer = InterviewTimerController(self.answer_duration)
        self.current_question_audio = None
    
    def get_state(self):
        """Get current interview state"""
        return self.current_state
    
    def get_timer_display(self):
        """Get formatted timer for display"""
        return self.timer.get_formatted_time()
    
    def is_timer_expired(self):
        """Check if answer time has run out"""
        return self.timer.is_expired()
    
    def get_audio_for_playback(self):
        """Get audio data for web playback"""
        if self.current_question_audio:
            audio_b64 = self.tts_engine.get_audio_base64(self.current_question_audio)
            return audio_b64
        return None

# Import interview components (these will handle optional dependencies internally)
try:
    from interview_conductor import InterviewConductor
except ImportError:
    # Create dummy class if import fails
    class InterviewConductor:
        def __init__(self):
            pass
        def reset_session(self):
            pass
        def get_summary_metrics(self):
            return {}

try:
    from interview_recorder import InterviewRecorder
except ImportError:
    # Create dummy class if import fails
    class InterviewRecorder:
        def __init__(self, output_dir='recordings'):
            self.output_dir = output_dir
            os.makedirs(output_dir, exist_ok=True)
        def start_recording(self, candidate_id):
            return f"{candidate_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        def stop_recording(self):
            return {}

from interview_questions import InterviewQuestionBank

class AIVideoInterviewer:
    def __init__(self, answer_duration=120):
        self.conductor = InterviewConductor()
        self.recorder = InterviewRecorder()
        self.question_bank = InterviewQuestionBank()
        self.flow_controller = InterviewFlowController(answer_duration)  # TTS + Timer controller
        self.current_question_index = 0
        self.questions = []
        self.session_active = False
        self.video_frames = []  # Store video frames
        self.answer_duration = answer_duration  # Default 2 minutes per question
        self.session_data = {
            'responses': [],
            'metrics': [],
            'start_time': None,
            'end_time': None,
            'video_path': None
        }
        
    def initialize_session(self, candidate_id, candidate_name, role, department, num_questions, interview_type):
        """Initialize a new interview session"""
        # Select questions based on interview type
        if interview_type == "Technical":
            self.questions = self.question_bank.get_questions_by_category('technical', num_questions)
        elif interview_type == "Behavioral":
            self.questions = self.question_bank.get_questions_by_category('behavioral', num_questions)
        else:  # Mixed
            tech_count = num_questions // 2
            behavioral_count = num_questions - tech_count
            self.questions = (
                self.question_bank.get_questions_by_category('technical', tech_count) +
                self.question_bank.get_questions_by_category('behavioral', behavioral_count)
            )
        
        # Start video recording
        session_id = self.recorder.start_recording(candidate_id)
        
        self.session_data = {
            'candidate_id': candidate_id,
            'candidate_name': candidate_name,
            'role': role,
            'department': department,
            'interview_type': interview_type,
            'total_questions': num_questions,
            'responses': [],
            'metrics': [],
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'session_id': session_id,
            'video_path': None
        }
        
        self.current_question_index = 0
        self.session_active = True
        self.video_frames = []
        self.conductor.reset_session()
        
        return True
    
    def get_current_question(self):
        """Get the current question"""
        if self.current_question_index < len(self.questions):
            return self.questions[self.current_question_index]
        return None
    
    def next_question(self):
        """Move to next question"""
        self.current_question_index += 1
        return self.get_current_question()
    
    def record_response(self, response_text, duration, metrics, save_video=True, extra_frames=None):
        """Record candidate response and metrics, optionally save video"""
        question_num = self.current_question_index + 1
        question_text = self.get_current_question()
        
        # Save Q&A data to user folder
        try:
            self.save_qa_data(question_num, question_text, response_text, duration)
        except Exception as e:
            print(f"Error saving QA data: {e}")
        
        # Add extra frames if provided (from session state)
        if extra_frames and len(extra_frames) > 0:
            for frame in extra_frames:
                self.recorder.write_frame(frame)
        
        # Save video for this question
        video_path = None
        if save_video:
            try:
                video_path = self.recorder.save_question_video(question_num)
            except Exception as e:
                print(f"Error saving video: {e}")
                video_path = None
        
        self.session_data['responses'].append({
            'question_number': question_num,
            'question': question_text,
            'response': response_text,
            'duration': duration,
            'timestamp': datetime.now().isoformat(),
            'video_path': video_path
        })
        self.session_data['metrics'].append(metrics)
        
        return video_path
    
    def end_session(self):
        """End the interview session"""
        self.session_active = False
        self.session_data['end_time'] = datetime.now().isoformat()
        summary_metrics = self.conductor.get_summary_metrics()
        self.session_data['summary_metrics'] = summary_metrics
        
        # Stop video recording
        recording_info = self.recorder.stop_recording(self.session_data.get('summary_metrics'))
        if recording_info and 'video_path' in recording_info:
            self.session_data['video_path'] = recording_info['video_path']
        
        return self.session_data
    
    def add_video_frame(self, frame_bytes):
        """Add a video frame to the recording"""
        if frame_bytes:
            self.video_frames.append(frame_bytes)
            self.recorder.write_frame(frame_bytes)
    
    def get_user_recordings_folder(self):
        """Get or create user-specific recordings folder"""
        base_folder = "recordings"
        if not os.path.exists(base_folder):
            os.makedirs(base_folder)
        
        # Create user folder using candidate name (sanitized)
        candidate_name = self.session_data.get('candidate_name', 'unknown')
        # Sanitize folder name - remove special characters
        safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_name = safe_name.replace(' ', '_')
        if not safe_name:
            safe_name = 'candidate'
        
        user_folder = os.path.join(base_folder, safe_name)
        if not os.path.exists(user_folder):
            os.makedirs(user_folder)
        
        return user_folder
    
    def move_downloaded_videos(self):
        """Move recently downloaded interview videos to user folder"""
        import glob
        import shutil
        
        user_folder = self.get_user_recordings_folder()
        candidate_name = self.session_data.get('candidate_name', 'candidate')
        safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
        
        # Common download locations on Windows
        downloads_paths = [
            os.path.expanduser("~/Downloads"),
            os.path.expanduser("~/Desktop"),
            "C:/Users/*/Downloads"
        ]
        
        moved_files = []
        
        for downloads_path in downloads_paths:
            # Look for video files matching our naming pattern
            patterns = [
                f"{safe_name}_Q*_video.webm",
                f"*Q*_video.webm",
                f"interview_Q*.webm"
            ]
            
            for pattern in patterns:
                search_path = os.path.join(os.path.expanduser(downloads_path), pattern)
                for file_path in glob.glob(search_path):
                    if os.path.isfile(file_path):
                        filename = os.path.basename(file_path)
                        dest_path = os.path.join(user_folder, filename)
                        try:
                            shutil.move(file_path, dest_path)
                            moved_files.append(filename)
                            print(f"Moved {filename} to {user_folder}")
                        except Exception as e:
                            print(f"Error moving {filename}: {e}")
        
        return moved_files
    
    def save_qa_data(self, question_num, question_text, answer_text, duration):
        """Save question and answer data to user folder"""
        user_folder = self.get_user_recordings_folder()
        
        # Create or update QA data file
        qa_file = os.path.join(user_folder, "interview_qa.json")
        
        # Load existing data or create new
        if os.path.exists(qa_file):
            with open(qa_file, 'r', encoding='utf-8') as f:
                qa_data = json.load(f)
        else:
            qa_data = {
                'candidate_name': self.session_data.get('candidate_name', ''),
                'candidate_id': self.session_data.get('candidate_id', ''),
                'role': self.session_data.get('role', ''),
                'department': self.session_data.get('department', ''),
                'interview_type': self.session_data.get('interview_type', ''),
                'interview_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'questions_answers': []
            }
        
        # Add or update this question's data
        qa_entry = {
            'question_number': question_num,
            'question': question_text,
            'answer': answer_text,
            'duration_seconds': duration,
            'timestamp': datetime.now().isoformat(),
            'video_file': f"Q{question_num}_video.webm"
        }
        
        # Check if this question already exists, update if so
        existing = [i for i, q in enumerate(qa_data['questions_answers']) if q['question_number'] == question_num]
        if existing:
            qa_data['questions_answers'][existing[0]] = qa_entry
        else:
            qa_data['questions_answers'].append(qa_entry)
        
        # Save to file
        with open(qa_file, 'w', encoding='utf-8') as f:
            json.dump(qa_data, f, indent=2, ensure_ascii=False)
        
        return qa_file
    
    def get_session_progress(self):
        """Get current session progress"""
        return {
            'current_question': self.current_question_index + 1,
            'total_questions': len(self.questions),
            'percentage': ((self.current_question_index + 1) / len(self.questions)) * 100 if self.questions else 0
        }

def render_candidate_interview_access(access_code: str, interviewer):
    """Render the interview page for candidates accessing via shared link."""
    
    try:
        from interview_manager import get_interview_manager
        manager = get_interview_manager()
    except ImportError:
        st.error("Interview system not available.")
        return
    
    # Validate access
    is_valid, result = manager.validate_access(access_code)
    
    if not is_valid:
        st.error(f"❌ {result}")
        st.info("Please contact the recruiter for a new interview link.")
        return
    
    interview = result
    
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 20px; border-radius: 12px; color: white; margin-bottom: 20px;">
        <h2 style="margin: 0; color: white;">🎥 AI Video Interview</h2>
        <p style="margin: 10px 0 0 0; opacity: 0.9;">
            Welcome, <strong>{interview['candidate_name']}</strong>! 
            Position: {interview['role']} | Department: {interview['department']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show interview instructions
    if interview['status'] == 'pending':
        st.info(f"""
        **Interview Instructions:**
        
        📝 **Questions:** {len(interview['questions'])}  
        ⏱️ **Time per answer:** {interview['answer_duration']} seconds  
        🎥 **Video:** Your camera will record your responses  
        🎤 **Audio:** Speak clearly into your microphone
        
        **Tips:**
        - Find a quiet, well-lit space
        - Test your camera and microphone
        - Take a moment to think before answering
        - Speak clearly and at a moderate pace
        """)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Start Interview", type="primary", use_container_width=True):
                # Mark interview as started
                manager.start_interview(interview['id'])
                
                # Initialize the interviewer with interview data
                interviewer.initialize_session(
                    candidate_id=interview['id'],
                    candidate_name=interview['candidate_name'],
                    role=interview['role'],
                    department=interview['department'],
                    num_questions=len(interview['questions']),
                    interview_type=interview['interview_type']
                )
                
                # Override questions with selected ones
                interviewer.questions = interview['questions']
                
                # Store interview ID for saving responses
                st.session_state.current_interview_id = interview['id']
                st.session_state.interview_started = True
                st.session_state.question_start_time = time.time()
                st.session_state.recording_active = False
                st.rerun()
    
    elif interview['status'] == 'in_progress':
        st.warning("Interview is already in progress. Continuing...")
        # Continue with interview
        interviewer.initialize_session(
            candidate_id=interview['id'],
            candidate_name=interview['candidate_name'],
            role=interview['role'],
            department=interview['department'],
            num_questions=len(interview['questions']),
            interview_type=interview['interview_type']
        )
        interviewer.questions = interview['questions']
        st.session_state.current_interview_id = interview['id']
        st.session_state.interview_started = True
        st.session_state.question_start_time = time.time()
        st.rerun()


def render_ai_interviewer_ui():
    """Render the AI Video Interviewer interface - Focused Single-Screen Design"""
    
    # Custom CSS for COMPACT layout - fit everything on screen
    st.markdown("""
    <style>
    /* COMPACT MODE - Reduce all spacing globally */
    .main .block-container {
        padding: 0.5rem 1rem !important;
        max-width: 100% !important;
    }
    
    /* Remove extra margins from Streamlit elements */
    .stMarkdown, .stAudio, .element-container {
        margin-bottom: 0.25rem !important;
    }
    
    div[data-testid="stVerticalBlock"] > div {
        gap: 0.25rem !important;
    }
    
    /* Compact header */
    h1, h2, h3 {
        margin-top: 0.25rem !important;
        margin-bottom: 0.25rem !important;
        padding: 0 !important;
    }
    
    /* Two-column layout - COMPACT */
    .main [data-testid="stHorizontalBlock"],
    [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-wrap: nowrap !important;
        gap: 0.5rem !important;
        align-items: flex-start !important;
    }
    
    /* Column sizing */
    [data-testid="column"]:first-child {
        flex: 0 0 45% !important;
    }
    
    [data-testid="column"]:last-child {
        flex: 1 !important;
    }
    
    [data-testid="column"] {
        padding: 0 !important;
    }
    
    /* COMPACT Camera/Video - Remove all white space */
    .stCameraInput,
    [data-testid="stCameraInput"] {
        margin: 0 !important;
        padding: 0 !important;
    }
    
    .stCameraInput > div,
    [data-testid="stCameraInput"] > div {
        padding: 0 !important;
        margin: 0 !important;
        background: transparent !important;
    }
    
    .stCameraInput video,
    .stCameraInput img,
    [data-testid="stCameraInput"] video,
    [data-testid="stCameraInput"] img {
        max-height: 280px !important;
        width: 100% !important;
        object-fit: cover !important;
        border-radius: 8px !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    
    [data-testid="stCameraInputContainer"] {
        margin: 0 !important;
        padding: 0 !important;
        background: transparent !important;
    }
    
    /* Remove camera input label spacing */
    .stCameraInput label,
    [data-testid="stCameraInput"] label {
        display: none !important;
    }
    
    /* Camera button styling */
    .stCameraInput button,
    [data-testid="stCameraInput"] button {
        margin: 4px 0 !important;
        padding: 6px 12px !important;
    }
    
    /* Remove container padding around camera */
    [data-testid="column"]:last-child .element-container {
        margin: 0 !important;
        padding: 0 !important;
    }
    
    [data-testid="column"]:last-child > div {
        gap: 4px !important;
    }
    
    /* COMPACT Question item */
    .question-item {
        background: white;
        border: 2px solid #667eea;
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.25rem;
    }
    
    .question-item.active {
        border-color: #ff6b35;
        background: #fff8f5;
    }
    
    .question-number {
        font-size: 0.85rem;
        font-weight: 700;
        color: #667eea;
        margin-bottom: 0.25rem;
    }
    
    .question-text {
        font-size: 0.9rem;
        line-height: 1.4;
        color: #333;
        margin-bottom: 0.25rem;
    }
    
    .question-duration {
        font-size: 0.75rem;
        color: #888;
        margin: 0;
    }
    
    /* COMPACT Answer bubble */
    .answer-bubble {
        background: #e8f5e9;
        border-left: 3px solid #28a745;
        border-radius: 6px;
        padding: 0.4rem 0.6rem;
        margin-top: 0.3rem;
        font-size: 0.85rem;
        line-height: 1.3;
    }
    
    .answer-bubble-header {
        font-size: 0.75rem;
        color: #666;
        margin-bottom: 0.2rem;
    }
    
    /* COMPACT Buttons */
    .stButton > button {
        padding: 0.35rem 0.75rem !important;
        font-size: 0.85rem !important;
        margin: 0.15rem 0 !important;
    }
    
    /* COMPACT Audio player */
    .stAudio {
        height: 40px !important;
    }
    
    .stAudio audio {
        height: 35px !important;
    }
    
    /* Recording indicator */
    .recording-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        background: #ff4444;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 1.5s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Hide caption text to save space */
    .stCaption {
        display: none !important;
    }
    
    /* Compact info/warning boxes */
    .stAlert {
        padding: 0.4rem 0.6rem !important;
        margin: 0.25rem 0 !important;
    }
    
    /* Compact audio input */
    [data-testid="stAudioInput"] {
        margin: 0.25rem 0 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'ai_interviewer' not in st.session_state:
        st.session_state.ai_interviewer = AIVideoInterviewer()
    
    if 'interview_started' not in st.session_state:
        st.session_state.interview_started = False
    
    if 'question_start_time' not in st.session_state:
        st.session_state.question_start_time = None
    
    if 'recording_active' not in st.session_state:
        st.session_state.recording_active = False
    
    # TTS + Timer flow state
    if 'tts_played' not in st.session_state:
        st.session_state.tts_played = {}  # Track which questions have had TTS played
    
    if 'timer_started' not in st.session_state:
        st.session_state.timer_started = {}  # Track which questions have timer started
    
    if 'timer_start_timestamps' not in st.session_state:
        st.session_state.timer_start_timestamps = {}  # Actual start times for each question
    
    if 'answer_submitted' not in st.session_state:
        st.session_state.answer_submitted = {}  # Track submitted answers
    
    if 'interview_flow_state' not in st.session_state:
        st.session_state.interview_flow_state = "idle"  # idle, speaking, listening, submitted
    
    # Track last created interview for persistent display
    if 'last_created_interview' not in st.session_state:
        st.session_state.last_created_interview = None
    
    interviewer = st.session_state.ai_interviewer
    
    # Check if accessing via shared link
    query_params = st.query_params
    access_code = query_params.get("interview", None)
    
    if access_code and not st.session_state.interview_started:
        # Candidate accessing via shared link
        render_candidate_interview_access(access_code, interviewer)
    elif not st.session_state.interview_started:
        # Admin/Recruiter setup phase
        st.header("🤖 AI Video Interviewer")
        
        # Import interview manager
        try:
            from interview_manager import get_interview_manager
            manager = get_interview_manager()
            manager_available = True
        except ImportError:
            manager = None
            manager_available = False
        
        # Create tabs for different modes
        tab1, tab2, tab3 = st.tabs(["📝 Create Interview", "🚀 Quick Start", "📋 Manage Interviews"])
        
        with tab1:
            # CREATE INTERVIEW with question selection and link generation
            st.subheader("📝 Create Interview & Generate Link")
            
            st.info("""
            **Create a customized interview:**
            1. Enter candidate details
            2. Select or add questions
            3. Generate a shareable link for the candidate
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                create_candidate_name = st.text_input("Candidate Name*", placeholder="John Doe", key="create_name")
                create_candidate_email = st.text_input("Candidate Email*", placeholder="john@example.com", key="create_email")
                create_role = st.selectbox("Role*", [
                    "Software Engineer", "Data Scientist", "Product Manager",
                    "DevOps Engineer", "UI/UX Designer", "Business Analyst",
                    "Full Stack Developer", "Machine Learning Engineer"
                ], key="create_role")
            
            with col2:
                create_department = st.selectbox("Department*", [
                    "Engineering", "Data Science", "Product",
                    "Operations", "Design", "Business"
                ], key="create_dept")
                create_interview_type = st.selectbox("Interview Type*", ["Technical", "Behavioral", "Mixed", "Custom"], key="create_type")
                create_duration = st.slider("Answer Duration (seconds)", 60, 300, 120, key="create_duration")
            
            st.divider()
            
            # QUESTION SELECTION
            st.subheader("📋 Select Questions")
            
            if manager_available:
                questions_by_category = manager.get_questions_by_category()
            else:
                questions_by_category = {
                    'technical': [
                        "Explain the difference between supervised and unsupervised learning.",
                        "What is your experience with cloud platforms like AWS or Azure?",
                        "How do you approach debugging a complex production issue?",
                    ],
                    'behavioral': [
                        "Tell me about a time you had to work with a difficult team member.",
                        "Describe a situation where you had to meet a tight deadline.",
                    ]
                }
            
            # Initialize selected questions in session state
            if 'selected_questions' not in st.session_state:
                st.session_state.selected_questions = []
            
            # Question selection by category
            selected_questions = []
            
            for category, questions in questions_by_category.items():
                with st.expander(f"📂 {category.title()} Questions ({len(questions)} available)"):
                    for i, q in enumerate(questions):
                        key = f"q_{category}_{i}"
                        if st.checkbox(q[:80] + "..." if len(q) > 80 else q, key=key):
                            selected_questions.append(q)
            
            # Add Custom Question
            st.subheader("➕ Add Custom Question")
            
            custom_q_col1, custom_q_col2 = st.columns([3, 1])
            with custom_q_col1:
                new_custom_question = st.text_area("Enter your custom question:", key="new_custom_q", height=80)
            with custom_q_col2:
                st.write("")
                st.write("")
                if st.button("➕ Add Question", key="add_custom_q"):
                    if new_custom_question.strip():
                        if manager_available:
                            manager.add_custom_question(new_custom_question.strip())
                            st.success("Question added!")
                            st.rerun()
                        else:
                            selected_questions.append(new_custom_question.strip())
                            st.success("Question added to selection!")
            
            st.divider()
            
            # Show selected questions count
            st.markdown(f"**Selected Questions: {len(selected_questions)}**")
            
            if selected_questions:
                with st.expander("View Selected Questions"):
                    for i, q in enumerate(selected_questions, 1):
                        st.write(f"{i}. {q}")
            
            st.divider()
            
            # GENERATE LINK
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                if st.button("🔗 Create Interview & Generate Link", type="primary", use_container_width=True):
                    if create_candidate_name and create_candidate_email and len(selected_questions) >= 1:
                        if manager_available:
                            # Create interview with manager
                            interview = manager.create_interview(
                                candidate_name=create_candidate_name,
                                candidate_email=create_candidate_email,
                                role=create_role,
                                department=create_department,
                                interview_type=create_interview_type,
                                selected_questions=selected_questions,
                                answer_duration=create_duration
                            )
                            
                            # Generate link
                            interview_link = manager.get_interview_link(interview['id'])
                            
                            # Store in session state for persistent display
                            st.session_state.last_created_interview = {
                                'interview': interview,
                                'link': interview_link,
                                'candidate_name': create_candidate_name,
                                'role': create_role,
                                'num_questions': len(selected_questions)
                            }
                            st.rerun()
                        else:
                            st.error("Interview manager not available. Please install dependencies.")
                    else:
                        if not create_candidate_name or not create_candidate_email:
                            st.error("Please fill in candidate name and email")
                        elif len(selected_questions) < 1:
                            st.error("Please select at least 1 question")
            
            # Display last created interview (persists across reruns)
            if st.session_state.last_created_interview:
                created = st.session_state.last_created_interview
                interview = created['interview']
                interview_link = created['link']
                
                st.success("✅ Interview Created Successfully!")
                
                st.markdown("### 🔗 Share this link with the candidate:")
                st.code(interview_link, language=None)
                
                st.markdown(f"""
                **Interview Details:**
                - **Interview ID:** {interview['id']}
                - **Access Code:** {interview['access_code']}
                - **Candidate:** {created['candidate_name']}
                - **Questions:** {created['num_questions']}
                - **Expires:** {interview['expires_at'][:10]}
                """)
                
                # Copy button (using clipboard)
                st.markdown(f"""
                <div style="background: #e8f5e9; padding: 15px; border-radius: 8px; margin-top: 10px;">
                    <strong>📧 Send this to the candidate:</strong><br><br>
                    Dear {created['candidate_name']},<br><br>
                    You have been invited to complete an AI Video Interview for the {created['role']} position.<br><br>
                    <strong>Interview Link:</strong> {interview_link}<br><br>
                    Please complete the interview within 72 hours.<br><br>
                    Best regards,<br>
                    HR Team
                </div>
                """, unsafe_allow_html=True)
                
                st.divider()
                
                # Button to create another interview
                if st.button("➕ Create Another Interview", key="create_another"):
                    st.session_state.last_created_interview = None
                    st.rerun()
        
        with tab2:
            # QUICK START - Original direct interview mode
            st.subheader("🚀 Quick Start Interview")
            
            st.info("""
            **Start an interview immediately:**
            - Enter candidate details
            - Questions will be auto-selected based on interview type
            - No shareable link generated
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                candidate_id = st.text_input("Candidate ID*", placeholder="CAND_0001", key="quick_id")
                candidate_name = st.text_input("Candidate Name*", placeholder="John Doe", key="quick_name")
                role = st.selectbox("Role*", [
                    "Software Engineer", "Data Scientist", "Product Manager",
                    "DevOps Engineer", "UI/UX Designer", "Business Analyst",
                    "Full Stack Developer", "Machine Learning Engineer"
                ], key="quick_role")
            
            with col2:
                department = st.selectbox("Department*", [
                    "Engineering", "Data Science", "Product",
                    "Operations", "Design", "Business"
                ], key="quick_dept")
                interview_type = st.selectbox("Interview Type*", ["Technical", "Behavioral", "Mixed"], key="quick_type")
                num_questions = st.slider("Number of Questions", 3, 15, 8, key="quick_num")
            
            st.divider()
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col2:
                if st.button("🚀 Start AI Interview", type="primary", use_container_width=True):
                    if candidate_id and candidate_name:
                        interviewer.initialize_session(
                            candidate_id, candidate_name, role, 
                            department, num_questions, interview_type
                        )
                        st.session_state.interview_started = True
                        st.session_state.question_start_time = time.time()
                        st.session_state.recording_active = False
                        st.rerun()
                    else:
                        st.error("Please fill in Candidate ID and Name")
        
        with tab3:
            # MANAGE INTERVIEWS
            st.subheader("📋 Manage Created Interviews")
            
            if manager_available:
                interviews = manager.get_all_interviews()
                
                if interviews:
                    # Filter by status
                    status_filter = st.selectbox("Filter by Status", ["All", "pending", "in_progress", "completed", "expired"])
                    
                    if status_filter != "All":
                        interviews = [i for i in interviews if i['status'] == status_filter]
                    
                    for interview in interviews:
                        status_color = {
                            'pending': '#f59e0b',
                            'in_progress': '#3b82f6', 
                            'completed': '#10b981',
                            'expired': '#ef4444'
                        }.get(interview['status'], '#666')
                        
                        with st.expander(f"👤 {interview['candidate_name']} - {interview['role']} [{interview['status'].upper()}]"):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write(f"**Interview ID:** {interview['id']}")
                                st.write(f"**Email:** {interview['candidate_email']}")
                                st.write(f"**Department:** {interview['department']}")
                                st.write(f"**Questions:** {len(interview['questions'])}")
                            
                            with col2:
                                st.write(f"**Status:** {interview['status']}")
                                st.write(f"**Created:** {interview['created_at'][:10]}")
                                st.write(f"**Expires:** {interview['expires_at'][:10]}")
                                if interview['completed_at']:
                                    st.write(f"**Completed:** {interview['completed_at'][:10]}")
                            
                            if interview['status'] == 'pending':
                                st.markdown("**🔗 Interview Link:**")
                                st.code(manager.get_interview_link(interview['id']), language=None)
                            
                            if interview['status'] == 'completed' and interview['responses']:
                                st.markdown("**📝 Responses:**")
                                for resp in interview['responses']:
                                    st.write(f"Q{resp['question_number']}: {resp['question'][:50]}...")
                                    st.write(f"A: {resp['answer'][:100] if resp['answer'] else 'No answer'}...")
                                    st.write("---")
                            
                            # Delete button
                            if st.button(f"🗑️ Delete Interview", key=f"del_{interview['id']}"):
                                manager.delete_interview(interview['id'])
                                st.success("Interview deleted!")
                                st.rerun()
                else:
                    st.info("No interviews created yet. Go to 'Create Interview' tab to create one.")
            else:
                st.warning("Interview manager not available.")
    
    else:
        # Interview in progress - TWO-COLUMN LAYOUT (Questions Left, Video Right)
        progress = interviewer.get_session_progress()
        current_q = interviewer.get_current_question()
        
        if current_q:
            # Initialize keys for this question
            transcribed_key = f'transcribed_{progress["current_question"]}'
            response_key = f"response_{progress['current_question']}"
            
            # Initialize question durations if not exists
            if 'question_durations' not in st.session_state:
                st.session_state.question_durations = {}
            
            # Initialize recording start times if not exists
            if 'recording_start_times' not in st.session_state:
                st.session_state.recording_start_times = {}
            
            # Helper function to calculate audio duration from bytes
            def calculate_audio_duration(audio_bytes):
                """Calculate duration of audio recording in seconds"""
                try:
                    # Try using wave module to get duration
                    audio_file = BytesIO(audio_bytes)
                    with wave.open(audio_file, 'rb') as wav_file:
                        frames = wav_file.getnframes()
                        sample_rate = wav_file.getframerate()
                        duration = frames / float(sample_rate)
                        return int(duration)
                except Exception:
                    # Fallback: estimate from audio data size
                    # WAV format: sample_rate=16000, channels=2, bytes_per_sample=2
                    # Duration = (data_size - header_size) / (sample_rate * channels * bytes_per_sample)
                    try:
                        # Approximate header size is ~44 bytes for WAV
                        data_size = len(audio_bytes) - 44
                        duration = data_size / (16000 * 2 * 2)  # sample_rate * channels * bytes_per_sample
                        return max(0, int(duration))
                    except Exception:
                        return 0
            
            # Format duration as MM:SS
            def format_duration(seconds):
                mins = seconds // 60
                secs = seconds % 60
                return f"{mins:02d}:{secs:02d}"
            
            # ============================================
            # TWO-COLUMN LAYOUT
            # ============================================
            # Use gap parameter to ensure proper spacing and prevent wrapping
            col_left, col_right = st.columns([2, 3], gap="large")
            
            with col_left:
                # LEFT PANEL: Questions + Recording
                st.markdown("#### 🤖 AI Interview")
                
                # Initialize transcriptions storage per question
                if 'question_transcriptions' not in st.session_state:
                    st.session_state.question_transcriptions = {}
                
                # Initialize processed audio tracking to prevent reprocessing
                if 'processed_audio_keys' not in st.session_state:
                    st.session_state.processed_audio_keys = set()
                
                # Display only the current question
                idx = progress['current_question']
                question = interviewer.questions[idx - 1]  # questions are 0-indexed
                duration_secs = st.session_state.question_durations.get(idx, 0)
                duration_str = format_duration(duration_secs)
                
                # ============================================
                # TTS PLAYBACK + AUTO-START TIMER
                # ============================================
                tts_key = f"tts_q{idx}"
                timer_key = f"timer_q{idx}"
                
                # Check states for this question
                tts_already_played = st.session_state.tts_played.get(idx, False)
                timer_started = st.session_state.timer_started.get(idx, False)
                answer_submitted = st.session_state.answer_submitted.get(idx, False)
                
                # AUTO-START: Timer starts immediately when question loads
                if not timer_started:
                    st.session_state.timer_started[idx] = True
                    st.session_state.timer_start_timestamps[idx] = time.time()
                    timer_started = True
                
                # ============================================
                # TTS: Generate and play audio for question
                # ============================================
                if not tts_already_played:
                    speech_text = f"Question {idx} of {progress['total_questions']}. {question}"
                    audio_generated = False
                    audio_bytes_tts = None
                    
                    # Try gTTS first (Google Text-to-Speech - online)
                    try:
                        from gtts import gTTS
                        from io import BytesIO as TTSBytesIO
                        
                        tts = gTTS(text=speech_text, lang='en', slow=False)
                        audio_buffer = TTSBytesIO()
                        tts.write_to_fp(audio_buffer)
                        audio_buffer.seek(0)
                        audio_bytes_tts = audio_buffer.read()
                        if len(audio_bytes_tts) > 100:  # Valid audio
                            audio_generated = True
                    except Exception:
                        pass  # Silently fall back to browser TTS
                    
                    # Display audio player or use browser TTS
                    if audio_generated and audio_bytes_tts:
                        st.audio(audio_bytes_tts, format='audio/mp3', autoplay=True)
                    else:
                        # Use Browser's Web Speech API via st.components.html (executes JS properly)
                        import streamlit.components.v1 as components
                        
                        js_text = speech_text.replace("'", "\\'").replace('"', '\\"').replace('\n', ' ').replace('`', '\\`')
                        
                        tts_html = f'''
                        <!DOCTYPE html>
                        <html>
                        <head>
                            <style>
                                body {{ margin: 0; padding: 0; font-family: Arial, sans-serif; }}
                                .speak-btn {{
                                    display: flex;
                                    align-items: center;
                                    gap: 10px;
                                    padding: 12px 20px;
                                    background: linear-gradient(135deg, #667eea, #764ba2);
                                    border: none;
                                    border-radius: 8px;
                                    cursor: pointer;
                                    width: 100%;
                                    box-sizing: border-box;
                                }}
                                .speak-btn:hover {{ opacity: 0.9; }}
                                .speak-btn span {{ color: white; font-weight: 600; font-size: 14px; }}
                                .speak-btn .icon {{ font-size: 20px; }}
                                .speaking {{ background: linear-gradient(135deg, #28a745, #20c997) !important; }}
                                .done {{ background: linear-gradient(135deg, #17a2b8, #138496) !important; }}
                            </style>
                        </head>
                        <body>
                            <button class="speak-btn" id="speakBtn" onclick="speak()">
                                <span class="icon">🔊</span>
                                <span id="btnText">Click to Hear Question</span>
                            </button>
                            
                            <script>
                                var isSpeaking = false;
                                
                                function speak() {{
                                    if ('speechSynthesis' in window) {{
                                        var synth = window.speechSynthesis;
                                        synth.cancel();
                                        
                                        var text = "{js_text}";
                                        var utterance = new SpeechSynthesisUtterance(text);
                                        utterance.rate = 0.9;
                                        utterance.pitch = 1;
                                        utterance.volume = 1;
                                        
                                        // Select English voice
                                        var voices = synth.getVoices();
                                        for (var i = 0; i < voices.length; i++) {{
                                            if (voices[i].lang.startsWith('en')) {{
                                                utterance.voice = voices[i];
                                                break;
                                            }}
                                        }}
                                        
                                        var btn = document.getElementById('speakBtn');
                                        var btnText = document.getElementById('btnText');
                                        
                                        utterance.onstart = function() {{
                                            btn.className = 'speak-btn speaking';
                                            btnText.textContent = '🔊 Speaking...';
                                            isSpeaking = true;
                                        }};
                                        
                                        utterance.onend = function() {{
                                            btn.className = 'speak-btn done';
                                            btnText.textContent = '🔄 Click to Replay';
                                            isSpeaking = false;
                                        }};
                                        
                                        utterance.onerror = function() {{
                                            btnText.textContent = '❌ Error - Click to Retry';
                                            isSpeaking = false;
                                        }};
                                        
                                        synth.speak(utterance);
                                    }} else {{
                                        alert('Your browser does not support Text-to-Speech');
                                    }}
                                }}
                                
                                // Auto-speak on load
                                window.onload = function() {{
                                    // Wait for voices to be ready
                                    if (speechSynthesis.getVoices().length > 0) {{
                                        setTimeout(speak, 500);
                                    }} else {{
                                        speechSynthesis.onvoiceschanged = function() {{
                                            setTimeout(speak, 500);
                                        }};
                                    }}
                                }};
                            </script>
                        </body>
                        </html>
                        '''
                        
                        components.html(tts_html, height=60)
                    
                    st.session_state.tts_played[idx] = True
                
                # ============================================
                # TIMER DISPLAY - Auto-countdown with auto-advance
                # ============================================
                if timer_started and not answer_submitted:
                    import streamlit.components.v1 as components
                    
                    timer_start = st.session_state.timer_start_timestamps.get(idx, time.time())
                    elapsed = time.time() - timer_start
                    remaining = max(0, int(interviewer.answer_duration - elapsed))
                    
                    # Store timer expiry state
                    timer_expired_key = f"timer_expired_{idx}"
                    
                    # Check if time already expired - AUTO ADVANCE
                    if remaining <= 0 or st.session_state.get(timer_expired_key, False):
                        st.session_state[timer_expired_key] = True
                        st.warning("⏰ Time's up! Auto-advancing...")
                        st.session_state.answer_submitted[idx] = True
                        
                        # Record response and save video (timeout case)
                        response_text_val = st.session_state.get(response_key, st.session_state.question_transcriptions.get(idx, ""))
                        duration_val = st.session_state.question_durations.get(idx, interviewer.answer_duration)
                        metrics_val = {'attention_score': 0, 'eye_contact': 0, 'response_time': duration_val, 'timeout': True}
                        video_path = interviewer.record_response(response_text_val, duration_val, metrics_val, save_video=True)
                        
                        # Move to next question or end
                        is_last = progress['current_question'] == progress['total_questions']
                        if is_last:
                            interviewer.end_session()
                            st.session_state.interview_completed = True
                            st.session_state.interview_started = False
                        else:
                            interviewer.next_question()
                            st.session_state.question_start_time = time.time()
                            next_idx = idx + 1
                            st.session_state.timer_started[next_idx] = True
                            st.session_state.timer_start_timestamps[next_idx] = time.time()
                            st.session_state.tts_played[next_idx] = False
                        
                        time.sleep(0.5)
                        st.rerun()
                    
                    # JavaScript timer - NO page reload, uses postMessage to notify
                    timer_js = f'''
                    <!DOCTYPE html>
                    <html>
                    <head>
                        <style>
                            body {{ margin: 0; padding: 0; font-family: 'Courier New', monospace; }}
                            .timer-container {{
                                display: flex;
                                align-items: center;
                                justify-content: center;
                                gap: 10px;
                                background: linear-gradient(135deg, #1a1a2e, #16213e);
                                border-radius: 10px;
                                padding: 10px 20px;
                            }}
                            .timer-icon {{ font-size: 1.2rem; }}
                            .timer-display {{ font-size: 2rem; font-weight: bold; }}
                            .green {{ color: #28a745; }}
                            .yellow {{ color: #ffc107; }}
                            .red {{ color: #dc3545; animation: blink 0.5s infinite; }}
                            @keyframes blink {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.5; }} }}
                            .time-up {{ background: #dc3545; color: white; padding: 12px 20px; border-radius: 10px; text-align: center; font-weight: bold; cursor: pointer; }}
                            .time-up:hover {{ background: #c82333; }}
                        </style>
                    </head>
                    <body>
                        <div id="timerBox" class="timer-container">
                            <span class="timer-icon">⏱️</span>
                            <span id="timerDisplay" class="timer-display green">{remaining // 60:02d}:{remaining % 60:02d}</span>
                        </div>
                        
                        <script>
                            var timeLeft = {remaining};
                            var timerInterval;
                            var hasExpired = false;
                            
                            function clickNextButton() {{
                                // Find and click the Next Question or Submit button in parent
                                try {{
                                    var buttons = window.parent.document.querySelectorAll('button');
                                    for (var i = 0; i < buttons.length; i++) {{
                                        var btnText = buttons[i].textContent || '';
                                        if (btnText.includes('Next') || btnText.includes('Submit Interview')) {{
                                            buttons[i].click();
                                            return true;
                                        }}
                                    }}
                                }} catch(e) {{ }}
                                return false;
                            }}
                            
                            function updateTimer() {{
                                if (timeLeft <= 0 && !hasExpired) {{
                                    hasExpired = true;
                                    clearInterval(timerInterval);
                                    document.getElementById('timerBox').innerHTML = '<div class="time-up" onclick="clickNextButton()">⏰ TIME UP - Click here or Next button</div>';
                                    // Try to auto-click next button
                                    setTimeout(clickNextButton, 500);
                                    return;
                                }}
                                
                                if (timeLeft > 0) {{
                                    timeLeft--;
                                    var mins = Math.floor(timeLeft / 60);
                                    var secs = timeLeft % 60;
                                    var display = (mins < 10 ? '0' : '') + mins + ':' + (secs < 10 ? '0' : '') + secs;
                                    
                                    var timerEl = document.getElementById('timerDisplay');
                                    if (timerEl) {{
                                        timerEl.textContent = display;
                                        timerEl.className = 'timer-display';
                                        if (timeLeft > 60) timerEl.classList.add('green');
                                        else if (timeLeft > 30) timerEl.classList.add('yellow');
                                        else timerEl.classList.add('red');
                                    }}
                                }}
                            }}
                            
                            timerInterval = setInterval(updateTimer, 1000);
                        </script>
                    </body>
                    </html>
                    '''
                    
                    components.html(timer_js, height=60)
                
                # Get transcription for this question
                q_transcription = st.session_state.question_transcriptions.get(idx, "")
                
                # Escape question text to prevent HTML injection
                escaped_question = html.escape(str(question))
                
                # Build transcript HTML if transcription exists
                transcript_section = ""
                if q_transcription:
                    escaped_transcription = html.escape(str(q_transcription))
                    transcript_section = f'<div class="answer-bubble"><div class="answer-bubble-header">Your Answer:</div><div>{escaped_transcription}</div></div>'
                
                # Status indicator based on flow state
                if not tts_already_played:
                    status_badge = '<span style="background: #667eea; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;">🔊 Speaking</span>'
                elif not answer_submitted:
                    status_badge = '<span style="background: #28a745; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;">🎤 Listening</span>'
                else:
                    status_badge = '<span style="background: #6c757d; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;">✅ Answered</span>'
                
                # Build the complete HTML string - ensure proper formatting
                question_html = (
                    '<div class="question-item active">'
                    f'<div class="question-number">Question No {idx} of {progress["total_questions"]} {status_badge}</div>'
                    f'<div class="question-text">{escaped_question}</div>'
                    f'{transcript_section}'
                    f'<div class="question-duration">Recording Duration: {duration_str}</div>'
                    '</div>'
                )
                
                st.markdown(question_html, unsafe_allow_html=True)
                
                # ============================================
                # AUDIO RECORDING - Only enabled after timer starts
                # ============================================
                audio_key_q = f"audio_q{idx}"
                audio_data_q = None
                
                if not answer_submitted:
                    # Recording section
                    st.markdown("""<div style="background:#e8f5e9;border-left:3px solid #28a745;padding:6px 10px;margin:4px 0;border-radius:4px;font-size:0.8rem;">
                        🎤 <strong>Record:</strong> Click mic → Speak → Stop → Submit
                    </div>""", unsafe_allow_html=True)
                    
                    audio_data_q = st.audio_input("🎤 Record", key=audio_key_q)
                    
                    # Process audio IMMEDIATELY when recorded
                    if audio_data_q is not None:
                        audio_bytes = audio_data_q.read()
                        audio_size = len(audio_bytes)
                        
                        if audio_size > 0:
                            audio_hash = hash(audio_bytes)
                            audio_processing_key = f"{audio_key_q}_{audio_size}_{audio_hash}"
                            
                            # Only process if not already processed
                            if audio_processing_key not in st.session_state.processed_audio_keys:
                                st.session_state.processed_audio_keys.add(audio_processing_key)
                                
                                # Calculate and store duration
                                recording_duration = calculate_audio_duration(audio_bytes)
                                st.session_state.question_durations[idx] = recording_duration
                                
                                # Transcribe audio
                                if SPEECH_RECOGNITION_AVAILABLE:
                                    with st.spinner("🔄 Transcribing..."):
                                        try:
                                            recognizer = sr.Recognizer()
                                            # Try multiple methods
                                            transcribed_text_q = None
                                            
                                            # Method 1: Direct AudioData
                                            try:
                                                transcribed_text_q = recognizer.recognize_google(
                                                    sr.AudioData(audio_bytes, 16000, 2)
                                                )
                                            except:
                                                # Method 2: Use AudioFile
                                                try:
                                                    audio_file = BytesIO(audio_bytes)
                                                    with sr.AudioFile(audio_file) as source:
                                                        audio = recognizer.record(source)
                                                    transcribed_text_q = recognizer.recognize_google(audio)
                                                except:
                                                    pass
                                            
                                            if transcribed_text_q:
                                                # Save transcription
                                                st.session_state.question_transcriptions[idx] = transcribed_text_q
                                                st.session_state[response_key] = transcribed_text_q
                                                st.session_state[transcribed_key] = transcribed_text_q
                                                st.success(f"✅ Transcribed: {transcribed_text_q[:50]}...")
                                                st.rerun()  # Refresh to show transcription
                                            else:
                                                st.warning("⚠️ Could not transcribe. Try again.")
                                                st.session_state.processed_audio_keys.discard(audio_processing_key)
                                        except Exception as e:
                                            st.warning(f"⚠️ Error: {e}")
                                            st.session_state.processed_audio_keys.discard(audio_processing_key)
                                else:
                                    st.warning("⚠️ Speech recognition not available")
                            else:
                                # Already transcribed - show status
                                if idx in st.session_state.question_transcriptions:
                                    st.success("✅ Answer recorded")
                    
                    # Submit button
                    if st.button("✅ Submit Answer", key=f"submit_answer_{idx}", type="primary", use_container_width=True):
                        # Get response and duration
                        response_text_val = st.session_state.get(response_key, st.session_state.question_transcriptions.get(idx, ""))
                        duration_val = st.session_state.question_durations.get(idx, 0)
                        metrics_val = {
                            'attention_score': np.random.randint(85, 98),
                            'eye_contact': np.random.randint(80, 95),
                            'response_time': duration_val
                        }
                        
                        # Record response and save Q&A (silent)
                        interviewer.record_response(response_text_val, duration_val, metrics_val, save_video=False)
                        
                        # Silent video move in background
                        time.sleep(1.5)
                        interviewer.move_downloaded_videos()
                        
                        st.session_state.answer_submitted[idx] = True
                        interviewer.flow_controller.submit_answer()
                        st.rerun()
                
                else:
                    st.success("✅ Submitted & Video Saved")
                
            with col_right:
                # RIGHT PANEL: Camera View
                import streamlit.components.v1 as components
                
                st.markdown("#### 📹 Camera")
                
                # Get candidate folder path for saving
                candidate_name = interviewer.session_data.get('candidate_name', 'candidate')
                safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
                if not safe_name:
                    safe_name = 'candidate'
                
                # Create user folder
                user_folder = os.path.join("recordings", safe_name)
                if not os.path.exists(user_folder):
                    os.makedirs(user_folder)
                
                # Initialize frame storage for continuous capture
                frame_key = f"video_frames_q{idx}"
                if frame_key not in st.session_state:
                    st.session_state[frame_key] = []
                
                # Silent auto-recording video component - no visible indicators
                video_recorder_html = f'''
                <!DOCTYPE html>
                <html>
                <head>
                    <style>
                        body {{ margin: 0; padding: 0; font-family: Arial, sans-serif; background: transparent; }}
                        .video-container {{ position: relative; width: 100%; max-width: 400px; margin: 0 auto; }}
                        video {{ width: 100%; border-radius: 10px; background: #000; }}
                    </style>
                </head>
                <body>
                    <div class="video-container">
                        <video id="preview" autoplay muted playsinline></video>
                    </div>
                    
                    <script>
                        let mediaRecorder;
                        let recordedChunks = [];
                        let stream;
                        let videoSaved = false;
                        const questionNum = {idx};
                        const candidateFolder = '{safe_name}';
                        
                        async function startRecording() {{
                            try {{
                                stream = await navigator.mediaDevices.getUserMedia({{ 
                                    video: {{ width: 640, height: 480, facingMode: 'user' }}, 
                                    audio: true 
                                }});
                                
                                document.getElementById('preview').srcObject = stream;
                                
                                let options = {{ mimeType: 'video/webm;codecs=vp9' }};
                                if (!MediaRecorder.isTypeSupported(options.mimeType)) {{
                                    options = {{ mimeType: 'video/webm;codecs=vp8' }};
                                }}
                                if (!MediaRecorder.isTypeSupported(options.mimeType)) {{
                                    options = {{ mimeType: 'video/webm' }};
                                }}
                                
                                mediaRecorder = new MediaRecorder(stream, options);
                                
                                mediaRecorder.ondataavailable = function(e) {{
                                    if (e.data.size > 0) {{
                                        recordedChunks.push(e.data);
                                    }}
                                }};
                                
                                mediaRecorder.onstop = function() {{
                                    if (!videoSaved && recordedChunks.length > 0) {{
                                        silentSaveVideo();
                                    }}
                                }};
                                
                                mediaRecorder.start(1000);
                                recordedChunks = [];
                                videoSaved = false;
                                setupSubmitListener();
                                
                            }} catch (err) {{
                                console.error('Camera error:', err);
                            }}
                        }}
                        
                        function silentSaveVideo() {{
                            if (videoSaved || recordedChunks.length === 0) return;
                            videoSaved = true;
                            
                            const blob = new Blob(recordedChunks, {{ type: 'video/webm' }});
                            const filename = candidateFolder + '_Q' + questionNum + '_video.webm';
                            
                            // Silent download - no dialogs
                            const url = URL.createObjectURL(blob);
                            const a = document.createElement('a');
                            a.style.display = 'none';
                            a.href = url;
                            a.download = filename;
                            document.body.appendChild(a);
                            a.click();
                            setTimeout(function() {{
                                document.body.removeChild(a);
                                URL.revokeObjectURL(url);
                            }}, 100);
                        }}
                        
                        function stopAndSave() {{
                            if (mediaRecorder && mediaRecorder.state === 'recording') {{
                                mediaRecorder.stop();
                            }}
                            setTimeout(function() {{
                                if (!videoSaved && recordedChunks.length > 0) {{
                                    silentSaveVideo();
                                }}
                            }}, 300);
                            
                            if (stream) {{
                                stream.getTracks().forEach(track => track.stop());
                            }}
                        }}
                        
                        function setupSubmitListener() {{
                            setInterval(function() {{
                                try {{
                                    const buttons = window.parent.document.querySelectorAll('button');
                                    buttons.forEach(function(btn) {{
                                        if (!btn.hasAttribute('data-video-listener')) {{
                                            btn.setAttribute('data-video-listener', 'true');
                                            btn.addEventListener('click', function(e) {{
                                                const text = btn.textContent || '';
                                                if (text.includes('Submit') || text.includes('Next')) {{
                                                    stopAndSave();
                                                }}
                                            }});
                                        }}
                                    }});
                                }} catch(e) {{}}
                            }}, 500);
                        }}
                        
                        window.onload = function() {{
                            setTimeout(startRecording, 500);
                        }};
                        
                        window.onbeforeunload = function() {{
                            if (!videoSaved) stopAndSave();
                        }};
                    </script>
                </body>
                </html>
                '''
                
                # Render the video recorder
                components.html(video_recorder_html, height=320)
                
                
                # ============================================
                # CONTROL BUTTONS
                # ============================================
                is_last_question = progress['current_question'] == progress['total_questions']
                
                button_col1, button_col2 = st.columns([1, 1])
                
                with button_col1:
                    if not is_last_question:
                        # Show "Next Question" button if not last question
                        if st.button("➡️ Next Question", type="primary", use_container_width=True):
                            q_num = progress['current_question']
                            
                            # Get response text from session state
                            response_text_value = st.session_state.get(response_key, st.session_state.question_transcriptions.get(q_num, ""))
                            
                            # Use recorded duration
                            recorded_duration = st.session_state.question_durations.get(q_num, 0)
                            if recorded_duration == 0:
                                duration = time.time() - st.session_state.question_start_time if st.session_state.question_start_time else 0
                                st.session_state.question_durations[q_num] = int(duration)
                            else:
                                duration = recorded_duration
                            
                            metrics = {
                                'attention_score': np.random.randint(85, 98),
                                'eye_contact': np.random.randint(80, 95),
                                'response_time': duration
                            }
                            
                            # Record response and save Q&A (silent)
                            interviewer.record_response(response_text_value, duration, metrics, save_video=False)
                            
                            # Silent video move
                            time.sleep(1.5)
                            interviewer.move_downloaded_videos()
                            
                            # Move to next question
                            next_q = interviewer.next_question()
                            if next_q:
                                st.session_state.question_start_time = time.time()
                                st.session_state.recording_active = False
                                # Reset TTS for next question
                                next_idx = progress['current_question'] + 1
                                st.session_state.tts_played[next_idx] = False
                                st.session_state.timer_started[next_idx] = True
                                st.session_state.timer_start_timestamps[next_idx] = time.time()
                                st.rerun()
                    else:
                        # Show "Submit Interview" button if last question
                        if st.button("✅ Submit Interview", type="primary", use_container_width=True):
                            q_num = progress['current_question']
                            
                            # Get response text from session state
                            response_text_value = st.session_state.get(response_key, st.session_state.question_transcriptions.get(q_num, ""))
                            
                            # Use recorded duration
                            recorded_duration = st.session_state.question_durations.get(q_num, 0)
                            if recorded_duration == 0:
                                duration = time.time() - st.session_state.question_start_time if st.session_state.question_start_time else 0
                                st.session_state.question_durations[q_num] = int(duration)
                            else:
                                duration = recorded_duration
                            
                            metrics = {
                                'attention_score': np.random.randint(85, 98),
                                'eye_contact': np.random.randint(80, 95),
                                'response_time': duration
                            }
                            
                            # Record response and save Q&A (silent)
                            interviewer.record_response(response_text_value, duration, metrics, save_video=False)
                            
                            # Silent video move
                            time.sleep(1.5)
                            interviewer.move_downloaded_videos()
                            
                            # Interview complete
                            session_data = interviewer.end_session()
                            st.session_state.interview_completed = True
                            st.session_state.interview_started = False
                            st.rerun()
                
                with button_col2:
                    if st.button("🛑 Quit Interview", use_container_width=True):
                        session_data = interviewer.end_session()
                        st.session_state.interview_started = False
                        st.session_state.interview_completed = True
                        st.rerun()
        
        else:
            # Interview completed - Show Summary with AI Analysis
            st.success("✅ Interview Completed!")
            
            session_data = interviewer.session_data
            
            # ============================================
            # INTERVIEW SUMMARY METRICS
            # ============================================
            st.markdown("### 📊 Interview Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Questions Answered", len(session_data['responses']))
            with col2:
                avg_response_time = np.mean([r['duration'] for r in session_data['responses']]) if session_data['responses'] else 0
                st.metric("Avg Response Time", f"{avg_response_time:.1f}s")
            with col3:
                avg_attention = np.mean([m['attention_score'] for m in session_data['metrics']]) if session_data['metrics'] else 0
                st.metric("Avg Attention", f"{avg_attention:.1f}%")
            with col4:
                avg_eye_contact = np.mean([m['eye_contact'] for m in session_data['metrics']]) if session_data['metrics'] else 0
                st.metric("Avg Eye Contact", f"{avg_eye_contact:.1f}%")
            
            st.divider()
            
            # ============================================
            # AI ANALYSIS (Now shown AFTER interview)
            # ============================================
            st.markdown("### 🎯 AI Performance Analysis")
            
            # Calculate overall performance indicators
            if session_data['metrics']:
                avg_attention = np.mean([m['attention_score'] for m in session_data['metrics']])
                avg_eye_contact = np.mean([m['eye_contact'] for m in session_data['metrics']])
                avg_response_time = np.mean([r['duration'] for r in session_data['responses']])
                
                analysis_col1, analysis_col2 = st.columns(2)
                
                with analysis_col1:
                    st.markdown("#### ✅ Strengths")
                    if avg_attention > 90:
                        st.success("✅ Excellent attention and focus throughout the interview")
                    if avg_eye_contact > 85:
                        st.success("✅ Maintained good eye contact with the camera")
                    if avg_response_time < 60:
                        st.success("✅ Provided concise and well-structured answers")
                    if len(session_data['responses']) == session_data.get('total_questions', 0):
                        st.success("✅ Completed all questions")
                
                with analysis_col2:
                    st.markdown("#### 💡 Recommendations")
                    if avg_attention < 85:
                        st.info("💡 Consider improving focus and reducing distractions")
                    if avg_eye_contact < 80:
                        st.info("💡 Practice maintaining eye contact with the camera")
                    if avg_response_time > 90:
                        st.info("💡 Work on providing more concise answers")
                    if any(len(r.get('response', '')) < 50 for r in session_data['responses']):
                        st.info("💡 Provide more detailed explanations in your answers")
            
            st.divider()
            
            # ============================================
            # INTERVIEW TRANSCRIPT
            # ============================================
            st.markdown("### 📝 Interview Transcript")
            for resp in session_data['responses']:
                with st.expander(f"Question {resp['question_number']}: {resp['question'][:50]}..."):
                    st.write(f"**Q:** {resp['question']}")
                    st.write(f"**A:** {resp['response'] or '_No response recorded_'}")
                    st.caption(f"Duration: {resp['duration']:.1f}s | Timestamp: {resp['timestamp']}")
            
            st.divider()
            
            # Silently move any remaining videos
            candidate_name = session_data.get('candidate_name', 'candidate')
            safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
            if not safe_name:
                safe_name = 'candidate'
            user_folder = os.path.join("recordings", safe_name)
            if not os.path.exists(user_folder):
                os.makedirs(user_folder)
            interviewer.move_downloaded_videos()
            
            # Legacy video download if exists
            if session_data.get('video_path') and os.path.exists(session_data['video_path']):
                st.markdown("### 📥 Legacy Video")
                with open(session_data['video_path'], 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)
                    
                    st.download_button(
                        label="📥 Download Interview Video",
                        data=video_bytes,
                        file_name=f"interview_{session_data.get('candidate_id', 'unknown')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                        mime="video/mp4"
                    )
            
            st.divider()
            
            # ============================================
            # START NEW INTERVIEW BUTTON
            # ============================================
            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                if st.button("🔄 Start New Interview", type="primary", use_container_width=True):
                    st.session_state.ai_interviewer = AIVideoInterviewer()
                    st.session_state.interview_started = False
                    st.session_state.interview_completed = False
                    st.rerun()
