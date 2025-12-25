import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import pickle
import os
import json
import glob
from pathlib import Path

from data_generator import generate_sample_data, get_feature_columns, get_feature_descriptions
from ml_model import train_model, predict_candidate_success, HiringPredictionModel
from pdf_generator import create_candidate_report_pdf, create_batch_report_pdf

st.set_page_config(
    page_title="Hire Sense - Predictive Hiring Analytics",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None
)

@st.cache_data
def load_sample_data():
    return generate_sample_data(n_samples=500)

@st.cache_resource
def train_predictive_model(df):
    feature_cols = get_feature_columns()
    result = train_model(df, feature_cols, target_column='successful', model_type='random_forest')
    return result

def render_candidate_interview_page(access_code: str):
    """
    Render the full-screen interview page for candidates accessing via shared link.
    This bypasses the main dashboard and shows only the interview interface.
    """
    import time
    import os
    import streamlit.components.v1 as components
    
    # Helper function to create candidate recordings folder
    def get_candidate_folder(candidate_name, interview_id):
        """Create and return candidate-specific recordings folder"""
        base_folder = "recordings"
        if not os.path.exists(base_folder):
            os.makedirs(base_folder)
        
        # Sanitize folder name
        safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_name = safe_name.replace(' ', '_')
        if not safe_name:
            safe_name = 'candidate'
        
        # Add interview ID to make unique
        folder_name = f"{safe_name}_{interview_id}"
        user_folder = os.path.join(base_folder, folder_name)
        if not os.path.exists(user_folder):
            os.makedirs(user_folder)
        
        return user_folder
    
    # Helper function to save interview Q&A data to recordings folder
    def save_interview_qa(folder_path, interview_data, responses):
        """Save interview Q&A data to JSON file in recordings folder"""
        from datetime import datetime
        
        qa_data = {
            'candidate_name': interview_data.get('candidate_name', ''),
            'candidate_id': interview_data.get('id', ''),
            'candidate_email': interview_data.get('candidate_email', ''),
            'role': interview_data.get('role', ''),
            'department': interview_data.get('department', ''),
            'interview_type': interview_data.get('interview_type', ''),
            'interview_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'questions_answers': []
        }
        
        for i, resp in enumerate(responses, 1):
            qa_entry = {
                'question_number': i,
                'question': resp.get('question', ''),
                'answer': resp.get('answer', ''),
                'duration_seconds': resp.get('duration', 0),
                'timestamp': datetime.now().isoformat(),
                'video_file': f"{interview_data.get('candidate_name', 'candidate')}_Q{i}_video.webm"
            }
            qa_data['questions_answers'].append(qa_entry)
        
        qa_file = os.path.join(folder_path, "interview_qa.json")
        with open(qa_file, 'w', encoding='utf-8') as f:
            json.dump(qa_data, f, indent=2, ensure_ascii=False)
        
        return qa_file
    
    # Hide sidebar completely for candidate view
    st.markdown("""
    <style>
    /* Hide sidebar completely */
    section[data-testid="stSidebar"] { display: none !important; }
    [data-testid="stSidebarNav"] { display: none !important; }
    
    /* Full width for candidate */
    .main, [data-testid="stAppViewContainer"] {
        margin-left: 0 !important;
        width: 100% !important;
    }
    
    /* Clean header */
    header[data-testid="stHeader"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Import interview manager
    try:
        from interview_manager import get_interview_manager
        manager = get_interview_manager()
    except ImportError:
        st.error("Interview system not available. Please contact the administrator.")
        return
    
    # Check if interview was already completed in this session
    if st.session_state.get('interview_completed_flag', False):
        render_interview_completion_page()
        return
    
    # Validate access code
    is_valid, result = manager.validate_access(access_code)
    
    # Special handling for completed interviews - show completion page
    if not is_valid:
        if "already been completed" in str(result):
            render_interview_completion_page()
            return
        
        st.markdown("""
        <div style="text-align: center; padding: 50px;">
            <h1 style="color: #ef4444;">❌ Invalid or Expired Link</h1>
            <p style="font-size: 1.2rem; color: #666;">{}</p>
            <p>Please contact your recruiter for a new interview link.</p>
        </div>
        """.format(result), unsafe_allow_html=True)
        return
    
    interview = result
    
    # Initialize session states for interview
    if 'candidate_interview_started' not in st.session_state:
        st.session_state.candidate_interview_started = False
    if 'candidate_current_question' not in st.session_state:
        st.session_state.candidate_current_question = 0
    if 'candidate_responses' not in st.session_state:
        st.session_state.candidate_responses = []
    if 'candidate_question_start_time' not in st.session_state:
        st.session_state.candidate_question_start_time = None
    if 'candidate_recordings_folder' not in st.session_state:
        st.session_state.candidate_recordings_folder = None
    
    # WELCOME SCREEN (before starting)
    if not st.session_state.candidate_interview_started:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 40px; border-radius: 16px; color: white; text-align: center; margin-bottom: 30px;">
            <h1 style="margin: 0; color: white; font-size: 2.5rem;">🎥 AI Video Interview</h1>
            <p style="margin: 15px 0 0 0; font-size: 1.3rem; opacity: 0.95;">
                Welcome, <strong>{interview['candidate_name']}</strong>!
            </p>
            <p style="margin: 10px 0 0 0; font-size: 1.1rem; opacity: 0.8;">
                Position: {interview['role']} | Department: {interview['department']}
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Interview details
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📝 Questions", len(interview['questions']))
        with col2:
            st.metric("⏱️ Time per Answer", f"{interview['answer_duration']}s")
        with col3:
            st.metric("📋 Type", interview['interview_type'])
        
        st.divider()
        
        st.markdown("""
        ### 📋 Instructions
        
        1. **🎥 Camera & Microphone:** Make sure your camera and microphone are enabled
        2. **🔇 Quiet Environment:** Find a quiet, well-lit space
        3. **⏱️ Time Limit:** You have a set time to answer each question
        4. **🎤 Speak Clearly:** Speak clearly into your microphone
        5. **💡 Take Your Time:** Think before you answer
        
        ---
        
        **Tips for Success:**
        - Look at the camera when speaking
        - Structure your answers (situation, action, result)
        - Be specific and give examples
        - Stay calm and be yourself
        """)
        
        st.divider()
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Start Interview", type="primary", use_container_width=True):
                manager.start_interview(interview['id'])
                # Create recordings folder for this candidate
                st.session_state.candidate_recordings_folder = get_candidate_folder(
                    interview['candidate_name'], 
                    interview['id']
                )
                st.session_state.candidate_interview_started = True
                st.session_state.candidate_current_question = 0
                st.session_state.candidate_question_start_time = time.time()
                st.rerun()
    
    else:
        # INTERVIEW IN PROGRESS - Same UI as Quick Start Interview
        import html as html_module
        from io import BytesIO
        
        # Check for speech recognition
        try:
            import speech_recognition as sr
            SPEECH_RECOGNITION_AVAILABLE = True
        except ImportError:
            SPEECH_RECOGNITION_AVAILABLE = False
        
        questions = interview['questions']
        current_q_idx = st.session_state.candidate_current_question
        answer_duration = interview.get('answer_duration', 120)
        
        # Initialize additional session states
        if 'candidate_transcriptions' not in st.session_state:
            st.session_state.candidate_transcriptions = {}
        if 'candidate_answer_submitted' not in st.session_state:
            st.session_state.candidate_answer_submitted = {}
        if 'candidate_processed_audio' not in st.session_state:
            st.session_state.candidate_processed_audio = set()
        if 'candidate_timer_started' not in st.session_state:
            st.session_state.candidate_timer_started = {}
        if 'candidate_tts_played' not in st.session_state:
            st.session_state.candidate_tts_played = {}
        
        # Ensure recordings folder exists
        if st.session_state.candidate_recordings_folder is None:
            st.session_state.candidate_recordings_folder = get_candidate_folder(
                interview['candidate_name'], 
                interview['id']
            )
        
        user_folder = st.session_state.candidate_recordings_folder
        candidate_name = interview.get('candidate_name', 'candidate')
        safe_name = "".join(c for c in candidate_name if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
        if not safe_name:
            safe_name = 'candidate'
        
        if current_q_idx < len(questions):
            current_question = questions[current_q_idx]
            idx = current_q_idx + 1  # 1-based index for display
            
            # Start timer if not started
            if idx not in st.session_state.candidate_timer_started:
                st.session_state.candidate_timer_started[idx] = True
                st.session_state.candidate_question_start_time = time.time()
            
            # Check if answer already submitted
            answer_submitted = st.session_state.candidate_answer_submitted.get(idx, False)
            tts_played = st.session_state.candidate_tts_played.get(idx, False)
            
            # ============================================
            # TWO-COLUMN LAYOUT (Same as Quick Start)
            # ============================================
            col_left, col_right = st.columns([2, 3], gap="large")
            
            with col_left:
                # LEFT PANEL: Questions + Recording
                st.markdown("#### 🤖 AI Interview")
                
                # ============================================
                # TTS PLAYBACK
                # ============================================
                if not tts_played:
                    speech_text = f"Question {idx} of {len(questions)}. {current_question}"
                    audio_generated = False
                    
                    try:
                        from gtts import gTTS
                        tts = gTTS(text=speech_text, lang='en', slow=False)
                        audio_buffer = BytesIO()
                        tts.write_to_fp(audio_buffer)
                        audio_buffer.seek(0)
                        audio_bytes_tts = audio_buffer.read()
                        if len(audio_bytes_tts) > 100:
                            st.audio(audio_bytes_tts, format='audio/mp3', autoplay=True)
                            audio_generated = True
                    except:
                        pass
                    
                    if not audio_generated:
                        # Browser TTS fallback
                        js_text = speech_text.replace("'", "\\'").replace('"', '\\"').replace('\n', ' ')
                        tts_html = f'''
                        <button class="speak-btn" onclick="speak()" style="display: flex; align-items: center; gap: 10px; padding: 12px 20px;
                                background: linear-gradient(135deg, #667eea, #764ba2); border: none; border-radius: 8px; cursor: pointer; width: 100%;">
                            <span style="font-size: 20px;">🔊</span>
                            <span style="color: white; font-weight: 600;">Click to Hear Question</span>
                        </button>
                        <script>
                            function speak() {{
                                if ('speechSynthesis' in window) {{
                                    var msg = new SpeechSynthesisUtterance("{js_text}");
                                    msg.rate = 0.9;
                                    window.speechSynthesis.speak(msg);
                                }}
                            }}
                            setTimeout(speak, 500);
                        </script>
                        '''
                        components.html(tts_html, height=60)
                    
                    st.session_state.candidate_tts_played[idx] = True
                
                # ============================================
                # TIMER DISPLAY
                # ============================================
                if not answer_submitted:
                    timer_start = st.session_state.candidate_question_start_time or time.time()
                    elapsed = time.time() - timer_start
                    remaining = max(0, int(answer_duration - elapsed))
                    
                    # Auto-advance if time expired
                    if remaining <= 0:
                        st.warning("⏰ Time's up! Auto-advancing...")
                        st.session_state.candidate_answer_submitted[idx] = True
                        
                        # Save empty response
                        transcription = st.session_state.candidate_transcriptions.get(idx, "")
                        st.session_state.candidate_responses.append({
                            'question': current_question,
                            'answer': transcription,
                            'duration': answer_duration
                        })
                        manager.save_response(interview['id'], idx, current_question, transcription, answer_duration)
                        
                        # Save progress
                        if st.session_state.candidate_recordings_folder:
                            save_interview_qa(st.session_state.candidate_recordings_folder, interview, st.session_state.candidate_responses)
                        
                        # Move to next
                        if current_q_idx < len(questions) - 1:
                            st.session_state.candidate_current_question += 1
                            st.session_state.candidate_question_start_time = time.time()
                        else:
                            manager.complete_interview(interview['id'])
                            st.session_state.candidate_current_question += 1
                        
                        time.sleep(0.5)
                        st.rerun()
                    
                    # Timer HTML
                    timer_js = f'''
                    <div style="display: flex; align-items: center; justify-content: center; gap: 10px;
                                background: linear-gradient(135deg, #1a1a2e, #16213e); border-radius: 10px; padding: 10px 20px;">
                        <span style="font-size: 1.2rem;">⏱️</span>
                        <span id="timer_{idx}" style="font-size: 2rem; font-weight: bold; 
                              color: {'#28a745' if remaining > 60 else '#ffc107' if remaining > 30 else '#dc3545'};">
                            {remaining // 60:02d}:{remaining % 60:02d}
                        </span>
                    </div>
                    <script>
                        var timeLeft_{idx} = {remaining};
                        setInterval(function() {{
                            if (timeLeft_{idx} > 0) {{
                                timeLeft_{idx}--;
                                var mins = Math.floor(timeLeft_{idx} / 60);
                                var secs = timeLeft_{idx} % 60;
                                var el = document.getElementById('timer_{idx}');
                                if (el) {{
                                    el.textContent = (mins < 10 ? '0' : '') + mins + ':' + (secs < 10 ? '0' : '') + secs;
                                    el.style.color = timeLeft_{idx} > 60 ? '#28a745' : timeLeft_{idx} > 30 ? '#ffc107' : '#dc3545';
                                }}
                            }}
                        }}, 1000);
                    </script>
                    '''
                    components.html(timer_js, height=60)
                
                # ============================================
                # QUESTION DISPLAY
                # ============================================
                escaped_question = html_module.escape(str(current_question))
                transcription = st.session_state.candidate_transcriptions.get(idx, "")
                
                transcript_html = ""
                if transcription:
                    escaped_trans = html_module.escape(str(transcription))
                    transcript_html = f'<div style="background: #e8f5e9; padding: 10px; border-radius: 8px; margin-top: 10px;"><strong>Your Answer:</strong> {escaped_trans}</div>'
                
                status_badge = '<span style="background: #28a745; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;">🎤 Listening</span>' if not answer_submitted else '<span style="background: #6c757d; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem;">✅ Answered</span>'
                
                st.markdown(f'''
                <div style="background: #f8f9fa; padding: 15px; border-radius: 12px; border-left: 4px solid #667eea;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <span style="font-weight: bold; color: #667eea;">Question {idx} of {len(questions)}</span>
                        {status_badge}
                    </div>
                    <div style="font-size: 1.1rem; color: #333; line-height: 1.5;">{escaped_question}</div>
                    {transcript_html}
                </div>
                ''', unsafe_allow_html=True)
                
                # ============================================
                # AUDIO RECORDING
                # ============================================
                if not answer_submitted:
                    st.markdown("""<div style="background:#e8f5e9;border-left:3px solid #28a745;padding:6px 10px;margin:8px 0;border-radius:4px;font-size:0.85rem;">
                        🎤 <strong>Record:</strong> Click mic → Speak → Stop → Submit
                    </div>""", unsafe_allow_html=True)
                    
                    audio_key = f"audio_q{idx}"
                    audio_data = st.audio_input("🎤 Record your answer", key=audio_key)
                    
                    # Process audio
                    if audio_data is not None:
                        audio_bytes = audio_data.read()
                        if len(audio_bytes) > 0:
                            audio_hash = hash(audio_bytes)
                            processing_key = f"{audio_key}_{len(audio_bytes)}_{audio_hash}"
                            
                            if processing_key not in st.session_state.candidate_processed_audio:
                                st.session_state.candidate_processed_audio.add(processing_key)
                                
                                if SPEECH_RECOGNITION_AVAILABLE:
                                    with st.spinner("🔄 Transcribing..."):
                                        try:
                                            recognizer = sr.Recognizer()
                                            audio_file = BytesIO(audio_bytes)
                                            with sr.AudioFile(audio_file) as source:
                                                audio = recognizer.record(source)
                                            transcribed = recognizer.recognize_google(audio)
                                            if transcribed:
                                                st.session_state.candidate_transcriptions[idx] = transcribed
                                                st.success(f"✅ Transcribed: {transcribed[:50]}...")
                                                st.rerun()
                                        except Exception as e:
                                            st.warning(f"⚠️ Could not transcribe: {e}")
                                            st.session_state.candidate_processed_audio.discard(processing_key)
                                else:
                                    st.warning("⚠️ Speech recognition not available. Type your answer below.")
                            else:
                                if idx in st.session_state.candidate_transcriptions:
                                    st.success("✅ Answer recorded")
                    
                    # Text backup
                    text_answer = st.text_area("Or type your answer:", key=f"text_{idx}", height=100, 
                                               placeholder="Type here if audio doesn't work...")
                    
                    # Submit button
                    if st.button("✅ Submit Answer", key=f"submit_{idx}", type="primary", use_container_width=True):
                        final_answer = st.session_state.candidate_transcriptions.get(idx, "") or text_answer
                        duration = time.time() - st.session_state.candidate_question_start_time
                        
                        # Save response
                        manager.save_response(interview['id'], idx, current_question, final_answer, duration)
                        st.session_state.candidate_responses.append({
                            'question': current_question,
                            'answer': final_answer,
                            'duration': duration
                        })
                        
                        # Save to recordings folder
                        if st.session_state.candidate_recordings_folder:
                            save_interview_qa(st.session_state.candidate_recordings_folder, interview, st.session_state.candidate_responses)
                        
                        st.session_state.candidate_answer_submitted[idx] = True
                        st.rerun()
                else:
                    st.success("✅ Answer Submitted")
                    
                    # Next/Submit Interview button
                    if current_q_idx < len(questions) - 1:
                        if st.button("➡️ Next Question", key=f"next_{idx}", type="primary", use_container_width=True):
                            st.session_state.candidate_current_question += 1
                            st.session_state.candidate_question_start_time = time.time()
                            st.rerun()
                    else:
                        if st.button("🎉 Complete Interview", key=f"complete_{idx}", type="primary", use_container_width=True):
                            manager.complete_interview(interview['id'])
                            st.session_state.candidate_current_question += 1
                            st.rerun()
            
            with col_right:
                # RIGHT PANEL: Camera View (Same as Quick Start)
                st.markdown("#### 📹 Camera")
                
                video_filename = f"{safe_name}_Q{idx}_video.webm"
                
                # Camera with auto-recording
                video_recorder_html = f'''
                <div style="position: relative; width: 100%; max-width: 100%;">
                    <video id="preview_{idx}" autoplay muted playsinline style="width: 100%; border-radius: 10px; background: #000;"></video>
                    <div id="recBadge_{idx}" style="position: absolute; top: 10px; right: 10px; background: #dc3545; color: white; 
                         padding: 4px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: bold; display: none;">
                        🔴 REC
                    </div>
                </div>
                <div id="controls_{idx}" style="margin-top: 10px; text-align: center;">
                    <button id="stopBtn_{idx}" onclick="stopRecording_{idx}()" style="background: #dc3545; color: white; border: none; 
                            padding: 8px 20px; border-radius: 6px; cursor: pointer; font-weight: bold; margin-right: 10px;">
                        ⏹️ Stop Recording
                    </button>
                    <a id="downloadBtn_{idx}" style="display: none; background: #28a745; color: white; padding: 8px 20px; 
                       border-radius: 6px; text-decoration: none; font-weight: bold;">
                        📥 Download Video
                    </a>
                </div>
                <script>
                    (function() {{
                        let stream_{idx};
                        let recorder_{idx};
                        let chunks_{idx} = [];
                        
                        async function start_{idx}() {{
                            try {{
                                stream_{idx} = await navigator.mediaDevices.getUserMedia({{ video: true, audio: true }});
                                document.getElementById('preview_{idx}').srcObject = stream_{idx};
                                
                                recorder_{idx} = new MediaRecorder(stream_{idx}, {{ mimeType: 'video/webm' }});
                                recorder_{idx}.ondataavailable = e => {{ if (e.data.size > 0) chunks_{idx}.push(e.data); }};
                                recorder_{idx}.onstop = () => {{
                                    const blob = new Blob(chunks_{idx}, {{ type: 'video/webm' }});
                                    const url = URL.createObjectURL(blob);
                                    const dl = document.getElementById('downloadBtn_{idx}');
                                    dl.href = url;
                                    dl.download = '{video_filename}';
                                    dl.style.display = 'inline-block';
                                    window.videoBlob_{idx} = blob;
                                }};
                                recorder_{idx}.start(1000);
                                document.getElementById('recBadge_{idx}').style.display = 'block';
                                window.recorder_{idx} = recorder_{idx};
                            }} catch (err) {{
                                console.log('Camera error:', err);
                            }}
                        }}
                        
                        window.stopRecording_{idx} = function() {{
                            if (window.recorder_{idx} && window.recorder_{idx}.state !== 'inactive') {{
                                window.recorder_{idx}.stop();
                                document.getElementById('recBadge_{idx}').style.display = 'none';
                                if (stream_{idx}) {{
                                    stream_{idx}.getTracks().forEach(t => t.stop());
                                }}
                            }}
                        }};
                        
                        start_{idx}();
                    }})();
                </script>
                '''
                components.html(video_recorder_html, height=350)
                
                # Video upload
                st.markdown("**📤 Upload recorded video:**")
                uploaded_video = st.file_uploader("Upload video", type=['webm', 'mp4'], key=f"upload_{idx}",
                                                  help="Stop recording, download, then upload here")
                
                if uploaded_video is not None:
                    video_path = os.path.join(user_folder, video_filename)
                    with open(video_path, 'wb') as f:
                        f.write(uploaded_video.read())
                    st.success(f"✅ Video saved!")
                
                # Progress
                st.divider()
                progress_pct = idx / len(questions)
                st.progress(progress_pct, text=f"Progress: {idx}/{len(questions)} questions")
        
        else:
            # INTERVIEW COMPLETED
            st.session_state.interview_completed_flag = True
            render_interview_completion_page()


def render_interview_completion_page():
    """Show the interview completion page."""
    st.markdown("""
    <div style="text-align: center; padding: 50px; background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                border-radius: 16px; color: white; margin: 20px 0;">
        <h1 style="color: white; margin: 0;">✅ Interview Completed!</h1>
        <p style="font-size: 1.3rem; opacity: 0.95; margin-top: 15px;">
            Thank you for completing your interview!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.balloons()
    
    st.success("""
    **What happens next?**
    
    - ✅ Your responses have been recorded and saved
    - 📧 The hiring team will review your interview
    - 📞 You will be contacted regarding the next steps
    
    **You may close this window now.**
    """)
    
    # Show summary if available
    if st.session_state.get('candidate_responses'):
        with st.expander("📝 View Your Responses"):
            for i, resp in enumerate(st.session_state.candidate_responses, 1):
                st.write(f"**Q{i}:** {resp['question']}")
                st.write(f"**A:** {resp['answer'] or '(No answer recorded)'}")
                st.write(f"Duration: {resp['duration']:.1f}s")
                st.write("---")


def load_interview_sessions(recordings_dir='recordings'):
    """Load all interview sessions from recordings directory"""
    sessions = []
    recordings_path = Path(recordings_dir)
    
    if not recordings_path.exists():
        return sessions
    
    # Find all video files
    video_files = list(recordings_path.glob('*.mp4')) + list(recordings_path.glob('*.avi'))
    
    for video_file in video_files:
        session_id = video_file.stem
        metadata_file = recordings_path / f"{session_id}_metadata.json"
        
        # Try to load metadata
        metadata = {}
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
            except:
                pass
        
        # Extract candidate info from filename if not in metadata
        if 'candidate_id' not in metadata:
            parts = session_id.split('_')
            if len(parts) >= 2:
                metadata['candidate_id'] = parts[0]
                if len(parts) >= 3:
                    try:
                        date_str = '_'.join(parts[1:3])
                        metadata['start_time'] = datetime.strptime(date_str, '%Y%m%d_%H%M%S').isoformat()
                    except:
                        metadata['start_time'] = datetime.fromtimestamp(video_file.stat().st_mtime).isoformat()
        
        # Get file info
        file_stat = video_file.stat()
        file_size_mb = file_stat.st_size / (1024 * 1024)
        
        session_data = {
            'session_id': session_id,
            'video_path': str(video_file),
            'candidate_id': metadata.get('candidate_id', 'Unknown'),
            'candidate_name': metadata.get('candidate_name', metadata.get('candidate_id', 'Unknown')),
            'start_time': metadata.get('start_time', datetime.fromtimestamp(file_stat.st_mtime).isoformat()),
            'end_time': metadata.get('end_time'),
            'role': metadata.get('role', 'N/A'),
            'department': metadata.get('department', 'N/A'),
            'interview_type': metadata.get('interview_type', 'N/A'),
            'file_size_mb': round(file_size_mb, 2),
            'responses': metadata.get('responses', []),
            'metrics': metadata.get('metrics', {}),
            'summary_metrics': metadata.get('summary_metrics', {}),
            'metadata': metadata
        }
        
        sessions.append(session_data)
    
    # Sort by start time (newest first)
    sessions.sort(key=lambda x: x['start_time'], reverse=True)
    return sessions

def format_duration(start_time, end_time):
    """Format duration between two timestamps"""
    try:
        start = datetime.fromisoformat(start_time)
        end = datetime.fromisoformat(end_time) if end_time else datetime.now()
        duration = end - start
        total_seconds = int(duration.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        
        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"
    except:
        return "N/A"

def main():
    # CHECK FOR INTERVIEW LINK ACCESS FIRST
    # If accessing via interview link, route directly to interview page
    query_params = st.query_params
    interview_access_code = query_params.get("interview", None)
    
    if interview_access_code:
        # Candidate accessing via shared interview link
        render_candidate_interview_page(interview_access_code)
        return  # Don't render the rest of the app
    
    st.markdown("""
        <style>
        /* Global Styles */
        .stApp {
            background: linear-gradient(to bottom, #f8fafc 0%, #f1f5f9 100%);
        }
        
        /* Customize Streamlit Header - Full Width & Responsive */
        header[data-testid="stHeader"] {
            background: white;
            border-bottom: 1px solid #e2e8f0;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
            padding: 0.75rem 1rem;
            height: auto;
            min-height: 60px;
            width: 100% !important;
            max-width: 100% !important;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            z-index: 999;
        }
        
        @media (min-width: 768px) {
            header[data-testid="stHeader"] {
                padding: 0.75rem 2rem;
            }
        }
        
        header[data-testid="stHeader"] > div {
            display: flex;
            align-items: center;
            justify-content: space-between;
            width: 100%;
            max-width: 100%;
        }
        
        /* Style the toolbar container - Responsive */
        [data-testid="stToolbar"] {
            display: flex;
            align-items: center;
            justify-content: space-between;
            width: 100%;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        
        @media (min-width: 768px) {
            [data-testid="stToolbar"] {
                gap: 1rem;
                flex-wrap: nowrap;
            }
        }
        
        [data-testid="stToolbar"] > div {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex: 1;
            width: 100%;
            min-width: 0;
        }
        
        @media (min-width: 768px) {
            [data-testid="stToolbar"] > div {
                gap: 1rem;
            }
        }
        
        /* Position sidebar below header - Responsive */
        section[data-testid="stSidebar"] {
            position: fixed !important;
            top: 60px !important;
            left: 0 !important;
            height: calc(100vh - 60px) !important;
            width: 280px !important;
            overflow-y: auto;
            overflow-x: hidden;
            z-index: 998;
            border-right: 1px solid #e2e8f0;
            border-top: 1px solid #e2e8f0;
            background: #f8fafc;
            transition: transform 0.3s ease;
            margin-right: 0 !important;
            padding-right: 0 !important;
        }
        
        @media (max-width: 768px) {
            section[data-testid="stSidebar"] {
                width: 100% !important;
                transform: translateX(-100%);
            }
            section[data-testid="stSidebar"].sidebar-open {
                transform: translateX(0);
            }
        }
        
        @media (min-width: 769px) and (max-width: 1024px) {
            section[data-testid="stSidebar"] {
                width: 240px !important;
            }
        }
        
        /* Ensure app container accounts for header */
        .stApp {
            padding-top: 0 !important;
        }
        
        /* Adjust main content area - Responsive & Aligned (No Gap) */
        .main {
            margin-left: 280px !important;
            padding-top: 60px !important;
            padding-left: 0 !important;
            width: calc(100% - 280px) !important;
            transition: margin-left 0.3s ease, width 0.3s ease;
            overflow-x: hidden;
            position: relative;
        }
        
        @media (max-width: 768px) {
            .main {
                margin-left: 0 !important;
                width: 100% !important;
            }
        }
        
        @media (min-width: 769px) and (max-width: 1024px) {
            .main {
                margin-left: 240px !important;
                width: calc(100% - 240px) !important;
            }
        }
        
        /* Remove default Streamlit spacing */
        .main > div {
            padding: 0 !important;
            margin: 0 !important;
        }
        
        /* Fix content alignment */
        [data-testid="stAppViewContainer"] > div > div {
            padding: 0 !important;
        }
        
        /* Adjust block container padding - Full Width Responsive */
        .main .block-container,
        .block-container {
            padding-top: 1rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-bottom: 1rem !important;
            max-width: none !important;
            width: 100% !important;
            margin: 0 !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
            box-sizing: border-box;
        }
        
        @media (min-width: 768px) {
            .main .block-container,
            .block-container {
                padding-left: 1.5rem !important;
                padding-right: 1.5rem !important;
                padding-top: 1rem !important;
            }
        }
        
        /* Ensure block container fills full width - No Top Padding */
        [data-testid="stMainBlockContainer"] {
            margin-left: 0 !important;
            margin-right: 0 !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-top: 0 !important;
            padding-bottom: 1rem !important;
            width: 100% !important;
            max-width: none !important;
            box-sizing: border-box;
        }
        
        @media (min-width: 768px) {
            [data-testid="stMainBlockContainer"] {
                padding-left: 1.5rem !important;
                padding-right: 1.5rem !important;
                padding-top: 0 !important;
            }
        }
        
        /* Remove all left spacing from nested containers */
        [data-testid="stMainBlockContainer"] > div {
            margin-left: 0 !important;
            padding-left: 0 !important;
            width: 100% !important;
            max-width: none !important;
            box-sizing: border-box;
        }
        
        /* Remove Streamlit's default max-width constraints completely */
        [data-testid="stMainBlockContainer"].block-container,
        .block-container {
            max-width: none !important;
            width: 100% !important;
            padding-left: 1rem !important;
            margin-left: 0 !important;
        }
        
        @media (min-width: 768px) {
            [data-testid="stMainBlockContainer"].block-container,
            .block-container {
                padding-left: 1.5rem !important;
            }
        }
        
        /* Remove excessive gaps from Streamlit elements */
        .main .element-container,
        [data-testid="stElementContainer"] {
            margin-bottom: 1rem !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
        }
        
        .main h1,
        .main h2,
        .main h3 {
            margin-top: 0.75rem !important;
            margin-bottom: 0.5rem !important;
            margin-left: 0 !important;
        }
        
        /* Fix vertical block spacing */
        [data-testid="stVerticalBlock"] {
            padding: 0 !important;
            margin: 0 !important;
        }
        
        /* Remove top padding from first vertical block in main content */
        [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"]:first-child,
        .main .block-container > div > [data-testid="stVerticalBlock"]:first-child,
        [data-testid="stAppViewContainer"] > div > div > [data-testid="stVerticalBlock"]:first-child {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
        
        /* Remove top padding from first element container in first vertical block */
        [data-testid="stVerticalBlock"]:first-child > [data-testid="stElementContainer"]:first-child {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
        
        /* Fix horizontal block spacing */
        [data-testid="stHorizontalBlock"] {
            padding: 0 !important;
            margin: 0 !important;
            gap: 0.5rem !important;
        }
        
        @media (min-width: 768px) {
            [data-testid="stHorizontalBlock"] {
                gap: 1rem !important;
            }
        }
        
        /* Fix spacing for metrics */
        .main [data-testid="stMetricContainer"] {
            margin-bottom: 0.5rem !important;
        }
        
        /* Remove gaps between columns */
        .main [data-testid="column"],
        [data-testid="stColumn"] {
            padding-left: 0.25rem !important;
            padding-right: 0.25rem !important;
            margin: 0 !important;
        }
        
        @media (min-width: 768px) {
            .main [data-testid="column"],
            [data-testid="stColumn"] {
                padding-left: 0.5rem !important;
                padding-right: 0.5rem !important;
            }
        }
        
        /* Fix chart containers */
        .main .js-plotly-plot {
            margin: 0 !important;
        }
        
        /* Remove extra spacing from dividers */
        .main hr {
            margin: 1rem 0 !important;
        }
        
        /* Fix alert boxes spacing */
        .main .stAlert {
            margin-bottom: 1rem !important;
        }
        
        /* Fix dataframe spacing */
        .main .stDataFrame {
            margin-bottom: 1rem !important;
        }
        
        /* Ensure content doesn't get hidden - Responsive & Aligned (No Gap) */
        [data-testid="stAppViewContainer"] {
            margin-left: 280px !important;
            padding-top: 60px !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
            width: calc(100% - 280px) !important;
            transition: margin-left 0.3s ease, width 0.3s ease;
            box-sizing: border-box;
        }
        
        @media (max-width: 768px) {
            [data-testid="stAppViewContainer"] {
                margin-left: 0 !important;
                width: 100% !important;
            }
        }
        
        @media (min-width: 769px) and (max-width: 1024px) {
            [data-testid="stAppViewContainer"] {
                margin-left: 240px !important;
                width: calc(100% - 240px) !important;
            }
        }
        
        /* Fix for main content wrapper - Remove all gaps & Fill Full Width */
        div[data-testid="stAppViewContainer"] > div {
            margin-left: 0 !important;
            margin-right: 0 !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
            width: 100% !important;
            max-width: none !important;
            box-sizing: border-box;
        }
        
        /* Ensure all nested divs fill full width */
        div[data-testid="stAppViewContainer"] > div > div {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Ensure all content sections are visible - Responsive & Aligned (No Gap) */
        section[data-testid="stMain"] {
            margin-left: 280px !important;
            padding-top: 0 !important;
            padding-left: 0 !important;
            padding-right: 0 !important;
            width: calc(100% - 280px) !important;
            transition: margin-left 0.3s ease, width 0.3s ease;
            box-sizing: border-box;
        }
        
        @media (max-width: 768px) {
            section[data-testid="stMain"] {
                margin-left: 0 !important;
                width: 100% !important;
                padding-top: 0 !important;
            }
        }
        
        @media (min-width: 769px) and (max-width: 1024px) {
            section[data-testid="stMain"] {
                margin-left: 240px !important;
                width: calc(100% - 240px) !important;
                padding-top: 0 !important;
            }
        }
        
        /* Remove any gap between sidebar and main content */
        section[data-testid="stMain"]::before {
            display: none !important;
        }
        
        /* Fix for any nested containers - Remove gaps */
        .main > div {
            width: 100% !important;
            padding: 0 !important;
            margin: 0 !important;
            margin-left: 0 !important;
            box-sizing: border-box;
        }
        
        /* Remove any gap from Streamlit's app container */
        .stApp > div {
            padding-left: 0 !important;
            margin-left: 0 !important;
        }
        
        /* Ensure no gap between sidebar border and content */
        section[data-testid="stSidebar"] + * {
            margin-left: 0 !important;
        }
        
        /* Use CSS Flexbox approach to eliminate gaps */
        .stApp {
            display: flex !important;
            flex-direction: row !important;
            align-items: flex-start !important;
        }
        
        /* Ensure main content starts exactly where sidebar ends */
        section[data-testid="stMain"],
        [data-testid="stAppViewContainer"],
        .main {
            flex: 1 !important;
            min-width: 0 !important;
        }
        
        /* Remove any default Streamlit spacing that creates gaps */
        .stApp [class*="block-container"] {
            margin-left: 0 !important;
        }
        
        /* Ensure all Streamlit containers have no left spacing & Fill Width */
        .stApp [class*="st"] {
            box-sizing: border-box;
        }
        
        /* Remove all max-width constraints from Streamlit's default styles */
        .stApp [class*="block-container"],
        .stApp [class*="BlockContainer"],
        .stApp [class*="blockContainer"] {
            max-width: none !important;
            width: 100% !important;
        }
        
        /* Ensure main content area fills full available width */
        section[data-testid="stMain"] > div,
        section[data-testid="stMain"] > div > div {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Remove centering that creates white space */
        .stApp [class*="center"],
        .stApp [style*="max-width"],
        .stApp [style*="margin: 0 auto"] {
            max-width: none !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
        }
        
        /* Force full width on all layout containers */
        [data-testid="stLayoutWrapper"],
        [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"] {
            width: 100% !important;
            max-width: none !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
        }
        
        /* Override any inline styles or computed styles that limit width */
        .stApp section[data-testid="stMain"] * {
            max-width: none !important;
        }
        
        /* Ensure charts and visualizations fill available width */
        .js-plotly-plot,
        .stPlotlyChart,
        [data-testid="stPlotlyChart"] {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Remove any fixed widths that create white space */
        .stApp [style*="width"] {
            max-width: none !important;
        }
        
        /* Ensure dataframes and tables fill width */
        .stDataFrame,
        [data-testid="stDataFrame"],
        .stDataFrame > div {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Make sure all content sections are fluid */
        .main > *,
        section[data-testid="stMain"] > * {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Remove Streamlit default max-width constraints - Full Width */
        .main .block-container,
        .block-container,
        [class*="block-container"] {
            max-width: none !important;
            width: 100% !important;
        }
        
        /* Remove all max-width from Streamlit containers */
        .stApp [class*="block-container"],
        .stApp [class*="BlockContainer"] {
            max-width: none !important;
            width: 100% !important;
        }
        
        /* Ensure all content containers fill full width */
        [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"],
        [data-testid="stLayoutWrapper"] {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Fix column gaps */
        [data-testid="column"] {
            gap: 0.5rem !important;
        }
        
        @media (min-width: 768px) {
            [data-testid="column"] {
                gap: 1rem !important;
            }
        }
        
        /* Remove excessive top spacing from first element */
        .main .block-container > div:first-child,
        [data-testid="stMainBlockContainer"] > div:first-child {
            margin-top: 0 !important;
            padding-top: 0 !important;
        }
        
        /* Remove top padding from first vertical block at any nesting level */
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]:first-of-type,
        .main [data-testid="stVerticalBlock"]:first-of-type {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
        
        /* Remove top padding from first element container in the page */
        [data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:first-of-type,
        .main [data-testid="stElementContainer"]:first-of-type {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
        
        /* Fix spacing for st.columns */
        .main [data-testid="column"] > div,
        [data-testid="stColumn"] > div {
            padding: 0 !important;
            margin: 0 !important;
        }
        
        /* Fix layout wrapper spacing */
        [data-testid="stLayoutWrapper"] {
            padding: 0 !important;
            margin: 0 !important;
            margin-bottom: 1rem !important;
        }
        
        /* Ensure proper alignment for all Streamlit widgets */
        .main .stSelectbox,
        .main .stTextInput,
        .main .stNumberInput,
        .main .stSlider,
        .main .stButton {
            margin-bottom: 0.75rem !important;
        }
        
        /* Fix tabs spacing */
        .main .stTabs {
            margin-bottom: 1rem !important;
        }
        
        /* Remove extra spacing from empty divs */
        .main .element-container:empty {
            display: none !important;
        }
        
        /* Ensure proper content flow */
        .main .block-container > *,
        [data-testid="stMainBlockContainer"] > * {
            margin-bottom: 1rem !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
        }
        
        .main .block-container > *:last-child,
        [data-testid="stMainBlockContainer"] > *:last-child {
            margin-bottom: 0 !important;
        }
        
        /* Remove any left padding from first child */
        [data-testid="stMainBlockContainer"] > div:first-child {
            padding-left: 0 !important;
            margin-left: 0 !important;
        }
        
        /* Fix markdown container spacing */
        [data-testid="stMarkdownContainer"] {
            padding: 0 !important;
            margin: 0 !important;
        }
        
        /* Fix for Streamlit's default spacing */
        .main [class*="st"] {
            box-sizing: border-box;
        }
        
        /* Ensure proper width for all content - Full Width */
        .main *,
        section[data-testid="stMain"] * {
            max-width: none !important;
        }
        
        /* Allow specific elements to have their natural width */
        .main img,
        .main svg,
        .main canvas {
            max-width: 100% !important;
        }
        
        /* Ensure all Streamlit containers fill available width */
        [data-testid="stElementContainer"],
        [data-testid="stColumn"],
        [data-testid="stMarkdownContainer"] {
            width: 100% !important;
            max-width: none !important;
        }
        
        /* Logo in Header - Responsive */
        .header-logo-container {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-shrink: 0;
            margin-left: 0;
        }
        
        @media (min-width: 768px) {
            .header-logo-container {
                gap: 12px;
            }
        }
        
        /* Search bar in header - Responsive */
        .header-search-wrapper {
            flex: 1;
            max-width: 500px;
            margin: 0 1rem;
            display: flex;
            align-items: center;
            justify-content: center;
            min-width: 0;
        }
        
        @media (min-width: 768px) {
            .header-search-wrapper {
                margin: 0 2rem;
            }
        }
        
        @media (max-width: 640px) {
            .header-search-wrapper {
                display: none;
            }
        }
        
        .header-search-wrapper input {
            width: 100%;
            padding: 0.5rem 1rem;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            font-size: 0.875rem;
            background: #f8fafc;
            transition: all 0.2s;
        }
        
        @media (min-width: 768px) {
            .header-search-wrapper input {
                font-size: 0.9rem;
            }
        }
        
        .header-search-wrapper input:focus {
            outline: none;
            border-color: #667eea;
            background: white;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        /* Header icons - Responsive */
        .header-icons-wrapper {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-shrink: 0;
        }
        
        @media (min-width: 768px) {
            .header-icons-wrapper {
                gap: 0.75rem;
            }
        }
        
        .header-icon-btn {
            width: 32px;
            height: 32px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            transition: all 0.2s ease;
            color: #64748b;
            font-size: 1rem;
            background: transparent;
            border: none;
        }
        
        @media (min-width: 768px) {
            .header-icon-btn {
                width: 36px;
                height: 36px;
                font-size: 1.2rem;
            }
        }
        
        .header-icon-btn:hover {
            background: #f1f5f9;
            transform: scale(1.05);
        }
        
        .header-icon-btn:active {
            transform: scale(0.95);
        }
        
        /* Adjust toolbar to make room for custom elements */
        .stAppToolbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            width: 100%;
        }
        
        /* Hide default menu button or adjust */
        #MainMenu {
            order: 10;
        }

        /* Header Styles */
        .main-header {
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            letter-spacing: -0.02em;
        }
        .sub-header {

            font-size: 1.1rem;
            color: #64748b;
            margin-bottom: 2.5rem;
            font-weight: 400;
            line-height: 1.6;
        }

        /* Card Styles */
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 16px;
            color: white;
            text-align: center;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
        }

        /* Badge Styles */
        .success-badge {
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white;
            padding: 0.4rem 1rem;
            border-radius: 24px;
            font-weight: 600;
            font-size: 0.875rem;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
            display: inline-block;
        }
        .warning-badge {
            background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
            color: white;
            padding: 0.4rem 1rem;
            border-radius: 24px;
            font-weight: 600;
            font-size: 0.875rem;
            box-shadow: 0 4px 12px rgba(245, 158, 11, 0.3);
            display: inline-block;
        }
        .danger-badge {
            background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
            color: white;
            padding: 0.4rem 1rem;
            border-radius: 24px;
            font-weight: 600;
            font-size: 0.875rem;
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.3);
            display: inline-block;
        }

        /* Metric Container */
        div[data-testid="metric-container"] {
            background: white;
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
            border: 1px solid #e2e8f0;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        div[data-testid="metric-container"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.1);
        }
        div[data-testid="metric-container"] label {
            font-weight: 600;
            color: #475569;
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        div[data-testid="metric-container"] [data-testid="stMetricValue"] {
            font-size: 2rem;
            font-weight: 700;
            color: #1e293b;
        }

        /* Sidebar Styles - Already positioned above */
        section[data-testid="stSidebar"] .stRadio label {
            color: #475569 !important;
            font-weight: 500;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            transition: all 0.2s ease;
            font-size: 0.9rem;
            margin-bottom: 0.25rem;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background: #f1f5f9;
            color: #1e293b !important;
        }
        section[data-testid="stSidebar"] .stRadio label p {
            color: #475569 !important;
        }
        section[data-testid="stSidebar"] .stRadio label:hover p {
            color: #1e293b !important;
        }
        section[data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] > div:first-child {
            background-color: #cbd5e1 !important;
            border-color: #94a3b8 !important;
        }
        section[data-testid="stSidebar"] .stRadio label[aria-checked="true"] {
            background: #e0e7ff;
            color: #1e293b !important;
            border-left: 3px solid #667eea;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] .stRadio label[aria-checked="true"] > div:first-child {
            background-color: #667eea !important;
            border-color: #667eea !important;
        }
        section[data-testid="stSidebar"] h1, 
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4 {
            color: #1e293b !important;
        }
        section[data-testid="stSidebar"] .stMarkdown {
            color: #64748b;
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            font-size: 0.9rem;
            line-height: 1.6;
        }

        /* Button Styles */
        .stButton button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            font-weight: 600;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
            transition: all 0.2s ease;
        }
        .stButton button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
        }

        /* Dataframe Styles */
        .stDataFrame {
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
        }

        /* Tab Styles */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: transparent;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: white;
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            font-weight: 600;
            color: #1e293b;
            border: 1px solid #e2e8f0;
            transition: all 0.2s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            border-color: #667eea;
            color: #667eea;
            background-color: #f8fafc;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white !important;
            border-color: transparent;
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
        }

        /* Divider Styles */
        hr {
            margin: 2rem 0;
            border: none;
            height: 1px;
            background: linear-gradient(90deg, transparent 0%, #e2e8f0 50%, transparent 100%);
        }

        /* Info/Warning/Success Boxes */
        .stAlert {
            border-radius: 12px;
            border-left: 4px solid;
            padding: 1rem 1.5rem;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        }

        /* Input Styles */
        .stSelectbox, .stMultiSelect, .stSlider, .stNumberInput {
            background: white;
            border-radius: 8px;
        }

        /* Header Subtext */
        .header-subtitle {
            font-size: 1rem;
            color: #64748b;
            margin-top: -1rem;
            margin-bottom: 2rem;
            font-weight: 400;
        }

        /* Chart Container - Responsive */
        .js-plotly-plot {
            border-radius: 12px;
            background: white;
            padding: 0.75rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
            width: 100% !important;
            max-width: 100% !important;
        }
        
        @media (min-width: 768px) {
            .js-plotly-plot {
                padding: 1rem;
            }
        }
        
        /* Responsive tables and dataframes */
        .stDataFrame {
            overflow-x: auto;
        }
        
        @media (max-width: 768px) {
            .stDataFrame {
                font-size: 0.875rem;
            }
        }
        
        /* Responsive metric cards */
        div[data-testid="metric-container"] {
            min-width: 0;
        }
        
        @media (max-width: 640px) {
            div[data-testid="metric-container"] {
                padding: 1rem;
            }
            
            div[data-testid="metric-container"] [data-testid="stMetricValue"] {
                font-size: 1.5rem;
            }
        }
        
        /* Mobile menu toggle button */
        .mobile-menu-toggle {
            display: none;
            width: 40px;
            height: 40px;
            border-radius: 8px;
            border: none;
            background: #f1f5f9;
            cursor: pointer;
            align-items: center;
            justify-content: center;
            font-size: 1.5rem;
            color: #475569;
            transition: all 0.2s ease;
            flex-shrink: 0;
        }
        
        .mobile-menu-toggle:hover {
            background: #e2e8f0;
            transform: scale(1.05);
        }
        
        .mobile-menu-toggle:active {
            transform: scale(0.95);
        }
        
        @media (max-width: 768px) {
            .mobile-menu-toggle {
                display: flex;
            }
        }
        
        /* Mobile sidebar overlay */
        @media (max-width: 768px) {
            section[data-testid="stSidebar"].sidebar-open::before {
                content: '';
                position: fixed;
                top: 60px;
                left: 0;
                right: 0;
                bottom: 0;
                background: rgba(0, 0, 0, 0.5);
                z-index: 997;
            }
        }
        
        /* Smooth scrolling */
        html {
            scroll-behavior: smooth;
        }
        
        /* Improve sidebar scrolling */
        section[data-testid="stSidebar"] {
            scrollbar-width: thin;
            scrollbar-color: #cbd5e1 #f8fafc;
        }
        
        section[data-testid="stSidebar"]::-webkit-scrollbar {
            width: 6px;
        }
        
        section[data-testid="stSidebar"]::-webkit-scrollbar-track {
            background: #f8fafc;
        }
        
        section[data-testid="stSidebar"]::-webkit-scrollbar-thumb {
            background: #cbd5e1;
            border-radius: 3px;
        }
        
        section[data-testid="stSidebar"]::-webkit-scrollbar-thumb:hover {
            background: #94a3b8;
        }
        
        /* Improve focus states for accessibility */
        .header-icon-btn:focus,
        .mobile-menu-toggle:focus,
        .header-search-wrapper input:focus {
            outline: 2px solid #667eea;
            outline-offset: 2px;
        }
        
        /* Better spacing for sidebar items on mobile */
        @media (max-width: 768px) {
            section[data-testid="stSidebar"] .stRadio label {
                padding: 0.5rem 0.75rem;
                font-size: 0.85rem;
            }
        }

        /* Logo Styles (used in both header and sidebar) */
        .logo-icon {
            display: flex;
            align-items: center;
            gap: 8px;
            position: relative;
            padding: 4px 0;
        }
        .logo-arrow-up {
            width: 0;
            height: 0;
            border-left: 7px solid transparent;
            border-right: 7px solid transparent;
            border-bottom: 12px solid #87CEEB;
        }
        .logo-person {
            width: 30px;
            height: 30px;
            background: #87CEEB;
            border-radius: 50% 50% 50% 50% / 60% 60% 40% 40%;
            position: relative;
        }
        .logo-arrow-curve {
            width: 24px;
            height: 24px;
            position: relative;
        }
        .logo-arrow-curve::before {
            content: '';
            position: absolute;
            width: 20px;
            height: 20px;
            border: 3px solid #90EE90;
            border-top: none;
            border-right: none;
            border-radius: 0 0 0 100%;
            top: 2px;
            left: 0;
        }
        .logo-arrow-curve::after {
            content: '';
            position: absolute;
            top: -2px;
            right: -2px;
            width: 0;
            height: 0;
            border-left: 5px solid transparent;
            border-right: 5px solid transparent;
            border-bottom: 8px solid #90EE90;
            transform: rotate(-45deg);
        }
        .logo-text {
            font-size: 1.25rem;
            font-weight: 700;
            color: #475569;
            letter-spacing: -0.02em;
            white-space: nowrap;
        }
        
        @media (min-width: 768px) {
            .logo-text {
                font-size: 1.5rem;
            }
        }
        
        @media (max-width: 480px) {
            .logo-text {
                font-size: 1rem;
            }
        }
        
        /* Sidebar logo */
        .sidebar-logo-container {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 0;
            margin: 0;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 1rem;
        }
        
        .sidebar-logo-text {
            font-size: 1.1rem;
            font-weight: 700;
            color: #1e293b;
            letter-spacing: -0.02em;
        }
        
        @media (min-width: 768px) {
            .sidebar-logo-text {
                font-size: 1.3rem;
            }
        }
        
        /* Remove sidebar header completely */
        [data-testid="stSidebarHeader"] {
            display: none !important;
        }
        
        /* Remove sidebar collapse/expand button */
        [data-testid="stSidebarCollapseButton"],
        button[data-testid="baseButton-header"],
        button[data-testid="stBaseButton-headerNoPadding"],
        button[aria-label*="Close"],
        button[aria-label*="Open"] {
            display: none !important;
        }
        
        /* Remove sidebar logo spacer */
        [data-testid="stLogoSpacer"] {
            display: none !important;
        }
        
        /* Remove top padding from sidebar */
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
        
        /* Align sidebar content to top - remove all top spacing */
        section[data-testid="stSidebar"] {
            padding-top: 0 !important;
        }
        
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
        
        /* Ensure sidebar logo aligns with header */
        section[data-testid="stSidebar"] .sidebar-logo-container {
            margin-top: 0 !important;
            padding-top: 0 !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # Inject custom elements into Streamlit header using JavaScript
    st.markdown("""
    <script>
    function injectHeaderElements() {
        const header = document.querySelector('header[data-testid="stHeader"]');
        if (!header) {
            setTimeout(injectHeaderElements, 100);
            return;
        }
        
        if (header.querySelector('.header-logo-container')) {
            return; // Already injected
        }
        
        const toolbar = header.querySelector('[data-testid="stToolbar"]');
        if (!toolbar) {
            setTimeout(injectHeaderElements, 100);
            return;
        }
        
        // Create logo container
        const logoContainer = document.createElement('div');
        logoContainer.className = 'header-logo-container';
        logoContainer.innerHTML = `
            <div class="logo-icon">
                <div class="logo-arrow-up"></div>
                <div class="logo-person"></div>
                <div class="logo-arrow-curve"></div>
            </div>
            <div class="logo-text">Hire Sense</div>
        `;
        
        // Create search wrapper
        const searchWrapper = document.createElement('div');
        searchWrapper.className = 'header-search-wrapper';
        searchWrapper.innerHTML = '<input type="text" placeholder="Search...">';
        
        // Create mobile menu toggle
        const mobileMenuToggle = document.createElement('button');
        mobileMenuToggle.className = 'mobile-menu-toggle';
        mobileMenuToggle.innerHTML = '☰';
        mobileMenuToggle.title = 'Toggle Menu';
        mobileMenuToggle.onclick = function() {
            const sidebar = document.querySelector('section[data-testid="stSidebar"]');
            if (sidebar) {
                sidebar.classList.toggle('sidebar-open');
            }
        };
        
        // Create icons wrapper
        const iconsWrapper = document.createElement('div');
        iconsWrapper.className = 'header-icons-wrapper';
        iconsWrapper.innerHTML = `
            <button class="header-icon-btn" title="Notifications">🔔</button>
            <button class="header-icon-btn" title="Profile">👤</button>
            <button class="header-icon-btn" title="Files">📁</button>
        `;
        
        // Find the inner div of toolbar
        const toolbarInnerDiv = toolbar.querySelector('div');
        
        if (toolbarInnerDiv) {
            // Clear existing content structure and rebuild
            const existingChildren = Array.from(toolbarInnerDiv.children);
            
            // Find status widget and menu button
            const statusWidget = toolbarInnerDiv.querySelector('[data-testid="stStatusWidget"]');
            const menuButton = toolbarInnerDiv.querySelector('#MainMenu');
            const toolbarActions = toolbarInnerDiv.querySelector('[data-testid="stToolbarActions"]');
            
            // Clear the div
            toolbarInnerDiv.innerHTML = '';
            
            // Add mobile menu toggle first (for mobile)
            toolbarInnerDiv.appendChild(mobileMenuToggle);
            
            // Add logo
            toolbarInnerDiv.appendChild(logoContainer);
            
            // Add search
            toolbarInnerDiv.appendChild(searchWrapper);
            
            // Add icons
            toolbarInnerDiv.appendChild(iconsWrapper);
            
            // Add back status widget if exists
            if (statusWidget) {
                toolbarInnerDiv.appendChild(statusWidget);
            }
            
            // Add back toolbar actions if exists
            if (toolbarActions) {
                toolbarInnerDiv.appendChild(toolbarActions);
            }
            
            // Add menu button last
            if (menuButton) {
                toolbarInnerDiv.appendChild(menuButton);
            }
            
            // Style the container
            toolbarInnerDiv.style.display = 'flex';
            toolbarInnerDiv.style.alignItems = 'center';
            toolbarInnerDiv.style.justifyContent = 'space-between';
            toolbarInnerDiv.style.width = '100%';
            toolbarInnerDiv.style.gap = '1rem';
        } else {
            // Fallback: append directly to toolbar
            toolbar.appendChild(logoContainer);
            toolbar.appendChild(searchWrapper);
            toolbar.appendChild(iconsWrapper);
        }
    }
    
    // Run on page load
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', injectHeaderElements);
    } else {
        injectHeaderElements();
    }
    
    // Also run after delays to catch dynamic content
    setTimeout(injectHeaderElements, 100);
    setTimeout(injectHeaderElements, 300);
    setTimeout(injectHeaderElements, 600);
    setTimeout(injectHeaderElements, 1000);
    
    // Watch for header changes
    const observer = new MutationObserver(function(mutations) {
        if (!document.querySelector('header[data-testid="stHeader"] .header-logo-container')) {
            injectHeaderElements();
        }
    });
    
    observer.observe(document.body, {
        childList: true,
        subtree: true
    });
    
    // Close mobile sidebar when clicking outside
    document.addEventListener('click', function(event) {
        const sidebar = document.querySelector('section[data-testid="stSidebar"]');
        const menuToggle = document.querySelector('.mobile-menu-toggle');
        
        if (window.innerWidth <= 768 && sidebar && sidebar.classList.contains('sidebar-open')) {
            if (!sidebar.contains(event.target) && !menuToggle.contains(event.target)) {
                sidebar.classList.remove('sidebar-open');
            }
        }
    });
    
    // Close sidebar on window resize if it becomes desktop view
    window.addEventListener('resize', function() {
        const sidebar = document.querySelector('section[data-testid="stSidebar"]');
        if (window.innerWidth > 768 && sidebar) {
            sidebar.classList.remove('sidebar-open');
        }
    });
    </script>
    """, unsafe_allow_html=True)

    with st.sidebar:
        # Sidebar Logo
        st.markdown("""
        <div class="sidebar-logo-container">
            <div class="logo-icon">
                <div class="logo-arrow-up"></div>
                <div class="logo-person"></div>
                <div class="logo-arrow-curve"></div>
            </div>
            <div class="sidebar-logo-text">Hire Sense</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Sidebar Title
        st.markdown("### Dashboard")
        
        # Flat navigation list without grouping
        page = st.radio(
            "Navigation",
            [
                "📊 Dashboard Overview",
                "👤 Candidate Predictions",
                "🔔 High-Potential Alerts",
                "📈 Model Performance",
                "🤖 Model Comparison",
                "🎯 Top Predictors",
                "🤖 AI Video Interviewer",
                "📋 Past Interviews",
                "🏢 Department Insights",
                "📊 Recruiter Tracking",
                "📁 Data Management"
            ],
            label_visibility="collapsed"
        )

    df = load_sample_data()
    model_result = train_predictive_model(df)
    model = model_result['model']

    if page == "📊 Dashboard Overview":
        show_dashboard_overview(df, model, model_result)
    elif page == "👤 Candidate Predictions":
        show_candidate_predictions(df, model)
    elif page == "🔔 High-Potential Alerts":
        show_high_potential_alerts(df, model)
    elif page == "📈 Model Performance":
        show_model_performance(model_result)
    elif page == "🤖 Model Comparison":
        show_model_comparison(df)
    elif page == "🎯 Top Predictors":
        show_top_predictors(model)
    elif page == "🏢 Department Insights":
        show_department_insights(df, model)
    elif page == "📊 Recruiter Tracking":
        show_recruiter_tracking(df, model)
    elif page == "🤖 AI Video Interviewer":
        # Hide sidebar for AI Video Interviewer to match standalone version
        st.markdown("""
        <style>
        /* Hide sidebar when on AI Video Interviewer page */
        section[data-testid="stSidebar"] {
            display: none !important;
        }
        
        /* Adjust main content to full width when sidebar is hidden */
        [data-testid="stAppViewContainer"],
        section[data-testid="stMain"],
        .main {
            margin-left: 0 !important;
            width: 100% !important;
        }
        
        /* Remove padding adjustments for AI Video Interviewer */
        [data-testid="stMainBlockContainer"],
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            max-width: 100% !important;
        }
        </style>
        """, unsafe_allow_html=True)
        from ai_video_interviewer import render_ai_interviewer_ui
        render_ai_interviewer_ui()
    elif page == "📋 Past Interviews":
        show_past_interviews()
    elif page == "📁 Data Management":
        show_data_management(df)

def show_dashboard_overview(df, model, model_result):
    st.header("Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    total_candidates = len(df)
    hired_candidates = df['hired'].sum()
    successful_hires = df['successful'].sum()
    avg_tenure = df[df['hired'] == 1]['tenure_months'].mean()

    with col1:
        st.metric("Total Candidates", f"{total_candidates:,}", help="Total candidates interviewed")
    with col2:
        st.metric("Hired", f"{hired_candidates:,}", f"{hired_candidates/total_candidates*100:.1f}%")
    with col3:
        st.metric("Successful Hires", f"{successful_hires:,}", f"{successful_hires/hired_candidates*100:.1f}%")
    with col4:
        st.metric("Avg Tenure", f"{avg_tenure:.1f} mo", help="Average tenure of hired candidates")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Performance Metrics")
        test_metrics = model_result['test_metrics']

        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC'],
            'Score': [
                test_metrics['accuracy'],
                test_metrics['precision'],
                test_metrics['recall'],
                test_metrics['f1_score'],
                test_metrics['roc_auc']
            ]
        })

        fig = go.Figure(go.Bar(
            x=metrics_df['Score'],
            y=metrics_df['Metric'],
            orientation='h',
            marker=dict(
                color=metrics_df['Score'],
                colorscale='Viridis',
                showscale=True
            ),
            text=[f'{score:.2%}' for score in metrics_df['Score']],
            textposition='auto',
        ))

        fig.update_layout(
            title={
                'text': "Model Evaluation Metrics",
                'font': {'size': 18, 'color': '#1e293b', 'family': 'Arial, sans-serif'}
            },
            xaxis_title="Score",
            yaxis_title="",
            height=400,
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Arial, sans-serif', color='#64748b'),
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Hiring Success Rate Over Time")

        df['interview_month'] = pd.to_datetime(df['interview_date']).dt.to_period('M').astype(str)
        monthly_stats = df[df['hired'] == 1].groupby('interview_month').agg({
            'successful': ['sum', 'count']
        }).reset_index()
        monthly_stats.columns = ['month', 'successful', 'total']
        monthly_stats['success_rate'] = monthly_stats['successful'] / monthly_stats['total'] * 100

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=monthly_stats['month'],
            y=monthly_stats['success_rate'],
            mode='lines+markers',
            name='Success Rate',
            line=dict(color='#667eea', width=3),
            marker=dict(size=8)
        ))

        fig.update_layout(
            title={
                'text': "Monthly Success Rate Trend",
                'font': {'size': 18, 'color': '#1e293b', 'family': 'Arial, sans-serif'}
            },
            xaxis_title="Month",
            yaxis_title="Success Rate (%)",
            height=400,
            hovermode='x unified',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Arial, sans-serif', color='#64748b'),
            margin=dict(l=20, r=20, t=60, b=20),
            xaxis=dict(showgrid=True, gridcolor='#f1f5f9'),
            yaxis=dict(showgrid=True, gridcolor='#f1f5f9')
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Success Distribution by Department")

        dept_stats = df[df['hired'] == 1].groupby('department').agg({
            'successful': ['sum', 'count']
        }).reset_index()
        dept_stats.columns = ['department', 'successful', 'total']
        dept_stats['success_rate'] = dept_stats['successful'] / dept_stats['total'] * 100
        dept_stats = dept_stats.sort_values('success_rate', ascending=True)

        fig = go.Figure(go.Bar(
            x=dept_stats['success_rate'],
            y=dept_stats['department'],
            orientation='h',
            marker=dict(color='#764ba2'),
            text=[f'{rate:.1f}%' for rate in dept_stats['success_rate']],
            textposition='auto',
        ))

        fig.update_layout(
            title="Success Rate by Department",
            xaxis_title="Success Rate (%)",
            yaxis_title="",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Score Distribution Analysis")

        feature_cols = get_feature_columns()
        score_cols = [col for col in feature_cols if 'score' in col and col != 'overall_score']

        avg_scores = df[df['successful'] == 1][score_cols].mean()
        avg_scores_unsuccessful = df[df['successful'] == 0][score_cols].mean()

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name='Successful Hires',
            x=[col.replace('_score', '').replace('_', ' ').title() for col in score_cols],
            y=avg_scores.values,
            marker_color='#10b981'
        ))

        fig.add_trace(go.Bar(
            name='Unsuccessful Hires',
            x=[col.replace('_score', '').replace('_', ' ').title() for col in score_cols],
            y=avg_scores_unsuccessful.values,
            marker_color='#ef4444'
        ))

        fig.update_layout(
            title="Average Scores: Successful vs Unsuccessful",
            xaxis_title="",
            yaxis_title="Average Score",
            height=400,
            barmode='group'
        )

        st.plotly_chart(fig, use_container_width=True)

def show_candidate_predictions(df, model):
    st.header("Candidate Success Predictions")

    st.subheader("Top Candidates by Predicted Success Probability")

    feature_cols = get_feature_columns()
    df_predict = df.copy()

    if 'success_probability' not in df_predict.columns:
        success_probs = model.predict_proba(df_predict[feature_cols])
        df_predict['success_probability'] = success_probs
        df_predict['success_percentage'] = (success_probs * 100).round(2)

    top_n = st.slider("Number of candidates to display", 10, 50, 20)

    df_top = df_predict.nlargest(top_n, 'success_probability')[
        ['candidate_id', 'role', 'department', 'overall_score', 
         'success_percentage', 'hired', 'successful']
    ].copy()

    def get_recommendation(prob):
        if prob >= 75:
            return '🟢 Strong Hire'
        elif prob >= 60:
            return '🟡 Hire'
        elif prob >= 45:
            return '🟠 Consider'
        else:
            return '🔴 Do Not Hire'

    df_top['Recommendation'] = df_top['success_percentage'].apply(get_recommendation)
    df_top['Status'] = df_top.apply(
        lambda x: '✅ Hired & Successful' if x['hired'] == 1 and x['successful'] == 1
        else '⚠️ Hired but Left' if x['hired'] == 1 and x['successful'] == 0
        else '❌ Not Hired',
        axis=1
    )

    display_df = df_top[['candidate_id', 'role', 'department', 'overall_score', 
                         'success_percentage', 'Recommendation', 'Status']].copy()
    display_df.columns = ['Candidate ID', 'Role', 'Department', 'Overall Score', 
                          'Success %', 'Recommendation', 'Actual Status']

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=600
    )

    st.divider()

    st.subheader("Detailed Candidate Analysis")

    candidate_id = st.selectbox(
        "Select a candidate for detailed analysis",
        df_predict['candidate_id'].tolist()
    )

    candidate_data = df_predict[df_predict['candidate_id'] == candidate_id].iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Success Probability", f"{candidate_data['success_percentage']:.1f}%")
    with col2:
        st.metric("Overall Score", f"{candidate_data['overall_score']:.1f}")
    with col3:
        recommendation = get_recommendation(candidate_data['success_percentage'])
        st.markdown(f"**Recommendation:** {recommendation}")

    st.subheader("Candidate Score Breakdown")

    score_cols = ['communication_score', 'technical_score', 'problem_solving_score', 
                  'domain_knowledge_score', 'cultural_fit_score']

    scores = [candidate_data[col] for col in score_cols]
    labels = [col.replace('_score', '').replace('_', ' ').title() for col in score_cols]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=scores,
        theta=labels,
        fill='toself',
        name='Candidate Scores',
        line=dict(color='#667eea')
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=False,
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Interview Metrics")
        st.write(f"**Department:** {candidate_data['department']}")
        st.write(f"**Role:** {candidate_data['role']}")
        st.write(f"**Interview Date:** {candidate_data['interview_date']}")
        st.write(f"**Interview Duration:** {candidate_data['interview_duration_min']:.1f} minutes")
        st.write(f"**Avg Response Time:** {candidate_data['avg_response_time_sec']:.1f} seconds")

    with col2:
        st.subheader("Qualitative Metrics")
        st.write(f"**Response Clarity:** {candidate_data['response_clarity']:.1f}/10")
        st.write(f"**Sentiment Score:** {candidate_data['sentiment_score']:.2f}")
        st.write(f"**Hired:** {'Yes' if candidate_data['hired'] == 1 else 'No'}")
        if candidate_data['hired'] == 1:
            st.write(f"**Tenure:** {candidate_data['tenure_months']:.1f} months")
            st.write(f"**Successful:** {'Yes' if candidate_data['successful'] == 1 else 'No'}")

def show_model_performance(model_result):
    st.header("Model Performance Analysis")

    test_metrics = model_result['test_metrics']
    train_metrics = model_result['train_metrics']

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Accuracy", f"{test_metrics['accuracy']:.2%}")
    with col2:
        st.metric("Precision", f"{test_metrics['precision']:.2%}")
    with col3:
        st.metric("Recall", f"{test_metrics['recall']:.2%}")
    with col4:
        st.metric("F1 Score", f"{test_metrics['f1_score']:.2%}")
    with col5:
        st.metric("ROC AUC", f"{test_metrics['roc_auc']:.2%}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Train vs Test Performance")

        metrics_comparison = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC'],
            'Training': [
                train_metrics['accuracy'],
                train_metrics['precision'],
                train_metrics['recall'],
                train_metrics['f1_score'],
                train_metrics['roc_auc']
            ],
            'Testing': [
                test_metrics['accuracy'],
                test_metrics['precision'],
                test_metrics['recall'],
                test_metrics['f1_score'],
                test_metrics['roc_auc']
            ]
        })

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name='Training',
            x=metrics_comparison['Metric'],
            y=metrics_comparison['Training'],
            marker_color='#667eea'
        ))

        fig.add_trace(go.Bar(
            name='Testing',
            x=metrics_comparison['Metric'],
            y=metrics_comparison['Testing'],
            marker_color='#764ba2'
        ))

        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Metric",
            yaxis_title="Score",
            barmode='group',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Prediction Distribution")

        model = model_result['model']
        X_test = model_result['X_test']
        y_test = model_result['y_test']

        y_pred_proba = model.predict_proba(X_test)

        pred_df = pd.DataFrame({
            'Probability': y_pred_proba,
            'Actual': ['Successful' if y == 1 else 'Unsuccessful' for y in y_test]
        })

        fig = px.histogram(
            pred_df,
            x='Probability',
            color='Actual',
            nbins=30,
            title="Predicted Probability Distribution",
            color_discrete_map={'Successful': '#10b981', 'Unsuccessful': '#ef4444'},
            barmode='overlay',
            opacity=0.7
        )

        fig.update_layout(
            xaxis_title="Predicted Success Probability",
            yaxis_title="Count",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Model Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **Model Type:** Random Forest Classifier

        **Training Set Size:** {} samples

        **Test Set Size:** {} samples

        **Key Strengths:**
        - High ROC AUC score indicates excellent discriminative ability
        - Balanced precision and recall for reliable predictions
        - Robust feature importance rankings
        """.format(len(model_result['X_train']), len(model_result['X_test'])))

    with col2:
        overfit_check = train_metrics['accuracy'] - test_metrics['accuracy']

        if overfit_check < 0.05:
            status = "✅ No signs of overfitting"
            color = "green"
        elif overfit_check < 0.10:
            status = "⚠️ Slight overfitting detected"
            color = "orange"
        else:
            status = "🔴 Overfitting present"
            color = "red"

        st.warning(f"""
        **Model Health Check:**

        Training Accuracy: {train_metrics['accuracy']:.2%}

        Testing Accuracy: {test_metrics['accuracy']:.2%}

        Difference: {overfit_check:.2%}

        **Status:** {status}
        """)

def show_top_predictors(model):
    st.header("Top Predictive Features")

    st.write("""
    This analysis shows which interview features have the strongest influence on predicting candidate success.
    Understanding these predictors helps recruiters focus on the most important aspects during candidate evaluation.
    """)

    feature_importance = model.get_feature_importance()
    feature_descriptions = get_feature_descriptions()

    feature_importance['description'] = feature_importance['feature'].map(feature_descriptions)
    feature_importance['importance_percentage'] = (feature_importance['importance'] * 100).round(2)

    col1, col2 = st.columns([2, 1])

    with col1:
        fig = go.Figure(go.Bar(
            x=feature_importance['importance_percentage'],
            y=feature_importance['feature'],
            orientation='h',
            marker=dict(
                color=feature_importance['importance_percentage'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Importance %")
            ),
            text=[f'{imp:.1f}%' for imp in feature_importance['importance_percentage']],
            textposition='auto',
        ))

        fig.update_layout(
            title="Feature Importance Rankings",
            xaxis_title="Importance (%)",
            yaxis_title="",
            height=500,
            yaxis={'categoryorder': 'total ascending'}
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Feature Details")

        for idx, row in feature_importance.head(5).iterrows():
            with st.container():
                st.markdown(f"**{idx + 1}. {row['feature'].replace('_', ' ').title()}**")
                st.progress(row['importance'])
                st.caption(row['description'])
                st.write(f"*Importance: {row['importance_percentage']:.2f}%*")
                st.divider()

    st.divider()

    st.subheader("Complete Feature Importance Table")

    display_df = feature_importance[['feature', 'importance_percentage', 'description']].copy()
    display_df.columns = ['Feature', 'Importance (%)', 'Description']
    display_df.index = range(1, len(display_df) + 1)

    st.dataframe(display_df, use_container_width=True, height=400)

    st.divider()

    st.subheader("Key Insights")

    top_3 = feature_importance.head(3)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Top Predictor",
            top_3.iloc[0]['feature'].replace('_', ' ').title(),
            f"{top_3.iloc[0]['importance_percentage']:.1f}%"
        )

    with col2:
        st.metric(
            "2nd Most Important",
            top_3.iloc[1]['feature'].replace('_', ' ').title(),
            f"{top_3.iloc[1]['importance_percentage']:.1f}%"
        )

    with col3:
        st.metric(
            "3rd Most Important",
            top_3.iloc[2]['feature'].replace('_', ' ').title(),
            f"{top_3.iloc[2]['importance_percentage']:.1f}%"
        )

def show_department_insights(df, model):
    st.header("Department & Role Insights")

    department = st.selectbox("Select Department", ['All Departments'] + sorted(df['department'].unique().tolist()))

    if department == 'All Departments':
        df_filtered = df
    else:
        df_filtered = df[df['department'] == department]

    col1, col2, col3, col4 = st.columns(4)

    total_interviewed = len(df_filtered)
    total_hired = df_filtered['hired'].sum()
    successful_hires = df_filtered['successful'].sum()
    avg_score = df_filtered['overall_score'].mean()

    with col1:
        st.metric("Interviewed", f"{total_interviewed:,}")
    with col2:
        st.metric("Hired", f"{total_hired:,}", f"{total_hired/total_interviewed*100:.1f}%")
    with col3:
        st.metric("Successful", f"{successful_hires:,}", f"{successful_hires/max(total_hired,1)*100:.1f}%")
    with col4:
        st.metric("Avg Score", f"{avg_score:.1f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Success Rate by Role")

        if department == 'All Departments':
            role_stats = df[df['hired'] == 1].groupby('role').agg({
                'successful': ['sum', 'count']
            }).reset_index()
        else:
            role_stats = df_filtered[df_filtered['hired'] == 1].groupby('role').agg({
                'successful': ['sum', 'count']
            }).reset_index()

        role_stats.columns = ['role', 'successful', 'total']
        role_stats['success_rate'] = (role_stats['successful'] / role_stats['total'] * 100).round(1)
        role_stats = role_stats.sort_values('success_rate', ascending=False).head(10)

        fig = px.bar(
            role_stats,
            x='success_rate',
            y='role',
            orientation='h',
            title="Top 10 Roles by Success Rate",
            color='success_rate',
            color_continuous_scale='Viridis',
            text='success_rate'
        )

        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            xaxis_title="Success Rate (%)",
            yaxis_title="",
            height=400,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Hiring Volume by Department")

        dept_volume = df.groupby('department').agg({
            'candidate_id': 'count',
            'hired': 'sum'
        }).reset_index()
        dept_volume.columns = ['department', 'interviewed', 'hired']
        dept_volume = dept_volume.sort_values('interviewed', ascending=False)

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name='Interviewed',
            x=dept_volume['department'],
            y=dept_volume['interviewed'],
            marker_color='#667eea'
        ))

        fig.add_trace(go.Bar(
            name='Hired',
            x=dept_volume['department'],
            y=dept_volume['hired'],
            marker_color='#10b981'
        ))

        fig.update_layout(
            title="Interview vs Hire Volume",
            xaxis_title="Department",
            yaxis_title="Count",
            barmode='group',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Department Performance Comparison")

    dept_performance = df[df['hired'] == 1].groupby('department').agg({
        'successful': lambda x: (x.sum() / len(x) * 100),
        'overall_score': 'mean',
        'tenure_months': 'mean',
        'candidate_id': 'count'
    }).reset_index()

    dept_performance.columns = ['Department', 'Success Rate (%)', 'Avg Score', 'Avg Tenure (mo)', 'Sample Size']
    dept_performance = dept_performance.round(2)
    dept_performance = dept_performance.sort_values('Success Rate (%)', ascending=False)

    st.dataframe(dept_performance, use_container_width=True, hide_index=True, height=300)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Score Distribution")

        fig = px.box(
            df_filtered,
            x='department' if department == 'All Departments' else 'role',
            y='overall_score',
            title=f"Overall Score Distribution by {'Department' if department == 'All Departments' else 'Role'}",
            color='department' if department == 'All Departments' else 'role'
        )

        fig.update_layout(
            xaxis_title="",
            yaxis_title="Overall Score",
            height=400,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Tenure Analysis")

        tenure_data = df_filtered[df_filtered['hired'] == 1]

        fig = px.histogram(
            tenure_data,
            x='tenure_months',
            color='successful',
            nbins=20,
            title="Tenure Distribution",
            color_discrete_map={1: '#10b981', 0: '#ef4444'},
            labels={'successful': 'Successful', 'tenure_months': 'Tenure (months)'}
        )

        fig.update_layout(
            xaxis_title="Tenure (months)",
            yaxis_title="Count",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

def show_past_interviews():
    """Display past interview recordings and their evaluations."""
    st.header("📋 Past Interview Recordings")
    
    st.info("""
    **Review Past Interviews**
    
    This section allows you to view all recorded AI video interviews, 
    review candidate responses, and see evaluation metrics.
    """)
    
    # Load interviews from Interview Manager (shared link interviews)
    manager_interviews = []
    try:
        from interview_manager import get_interview_manager
        manager = get_interview_manager()
        # Get completed interviews from manager
        manager_interviews = [i for i in manager.get_all_interviews() if i['status'] == 'completed' and i.get('responses')]
    except ImportError:
        pass
    
    recordings_path = Path("recordings")
    
    # Get all candidate folders from recordings
    candidate_folders = []
    if recordings_path.exists():
        candidate_folders = [f for f in recordings_path.iterdir() if f.is_dir() and (f / "interview_qa.json").exists()]
    
    total_interviews = len(candidate_folders) + len(manager_interviews)
    
    if total_interviews == 0:
        st.warning("📂 No interview recordings found. Conduct an AI Video Interview first.")
        return
    
    st.success(f"✅ Found {total_interviews} recorded interview(s) ({len(manager_interviews)} from shared links, {len(candidate_folders)} from direct interviews)")
    
    # Build combined list of candidate names
    candidate_names = [f.name for f in candidate_folders]
    # Add manager interview candidates (with interview ID to make unique)
    for mi in manager_interviews:
        display_name = f"{mi['candidate_name']} ({mi['id']})"
        if display_name not in candidate_names:
            candidate_names.append(display_name)
    
    selected_candidate = st.selectbox("Select Candidate to Review", ["All Candidates"] + candidate_names)
    
    st.divider()
    
    # ========== DISPLAY SHARED LINK INTERVIEWS (from Interview Manager) ==========
    for interview in manager_interviews:
        display_name = f"{interview['candidate_name']} ({interview['id']})"
        if selected_candidate != "All Candidates" and selected_candidate != display_name:
            continue
        
        # Calculate metrics from responses
        responses = interview.get('responses', [])
        total_questions = len(interview.get('questions', []))
        answered = len([r for r in responses if r.get('answer', '').strip()])
        total_duration = sum(r.get('duration_seconds', 0) for r in responses)
        
        # Calculate score using content-based evaluation
        response_scores = []
        question_evals = []
        
        try:
            from answer_evaluator import AnswerEvaluator
            evaluator = AnswerEvaluator()
            use_content_scoring = True
        except ImportError:
            evaluator = None
            use_content_scoring = False
        
        for r in responses:
            question_text = r.get('question', '')
            answer = r.get('answer', '').strip()
            
            if use_content_scoring and evaluator:
                eval_result = evaluator.evaluate_answer(question_text, answer)
                score = eval_result['total_score']
                question_evals.append(eval_result)
            else:
                if not answer:
                    score = 0
                elif len(answer) < 20:
                    score = 30
                elif len(answer) < 50:
                    score = 50
                elif len(answer) < 100:
                    score = 70
                else:
                    score = 90
                question_evals.append({'total_score': score, 'feedback': 'Length-based scoring'})
            
            response_scores.append(score)
        
        avg_score = sum(response_scores) / len(response_scores) if response_scores else 0
        completion_rate = (answered / total_questions * 100) if total_questions > 0 else 0
        overall_score = avg_score * 0.7 + completion_rate * 0.3
        
        # Recommendation
        if overall_score >= 75:
            recommendation = "✅ Strong Hire"
            rec_color = "#10b981"
        elif overall_score >= 60:
            recommendation = "👍 Hire"
            rec_color = "#3b82f6"
        elif overall_score >= 45:
            recommendation = "🤔 Consider"
            rec_color = "#f59e0b"
        else:
            recommendation = "❌ Do Not Hire"
            rec_color = "#ef4444"
        
        # Candidate Card - Shared Link Interview
        with st.expander(f"🔗 {interview['candidate_name']} - {interview.get('role', 'N/A')} ({recommendation}) [Shared Link]", expanded=(selected_candidate != "All Candidates")):
            
            # Header row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Questions", f"{answered}/{total_questions}")
            with col2:
                st.metric("Completion", f"{completion_rate:.0f}%")
            with col3:
                st.metric("Duration", f"{total_duration:.1f}s")
            with col4:
                st.metric("Score", f"{overall_score:.0f}/100")
            
            st.markdown(f"""
            <div style="background-color: {rec_color}20; border-left: 4px solid {rec_color}; padding: 10px; margin: 10px 0; border-radius: 4px;">
                <strong>Recommendation:</strong> {recommendation}
            </div>
            """, unsafe_allow_html=True)
            
            # Candidate Info
            st.markdown("#### 📋 Interview Details")
            info_col1, info_col2, info_col3 = st.columns(3)
            
            with info_col1:
                st.write(f"**Interview ID:** {interview['id']}")
                st.write(f"**Name:** {interview['candidate_name']}")
            with info_col2:
                st.write(f"**Role:** {interview.get('role', 'N/A')}")
                st.write(f"**Department:** {interview.get('department', 'N/A')}")
            with info_col3:
                st.write(f"**Interview Type:** {interview.get('interview_type', 'N/A')}")
                st.write(f"**Completed:** {interview.get('completed_at', 'N/A')[:10] if interview.get('completed_at') else 'N/A'}")
            
            st.divider()
            
            # Questions and Answers
            st.markdown("#### 📝 Questions & Answers")
            
            for i, r in enumerate(responses):
                q_score = response_scores[i] if i < len(response_scores) else 0
                q_eval = question_evals[i] if i < len(question_evals) else {}
                score_color = "#10b981" if q_score >= 60 else "#f59e0b" if q_score >= 40 else "#ef4444"
                
                feedback = q_eval.get('feedback', '')
                rec_text = q_eval.get('recommendation', '')
                
                answer_text = r.get('answer', '').strip() or '<em style="color: #999;">No response recorded</em>'
                
                st.markdown(f"""
                <div style="background: #f8f9fa; padding: 15px; border-radius: 8px; margin-bottom: 15px; border-left: 4px solid {score_color};">
                    <div style="font-weight: 600; color: #333; margin-bottom: 8px;">
                        Q{r.get('question_number', i+1)}: {r.get('question', 'N/A')}
                    </div>
                    <div style="background: white; padding: 10px; border-radius: 4px; margin-bottom: 8px; color: #555;">
                        <strong>Answer:</strong> {answer_text}
                    </div>
                    <div style="display: flex; gap: 20px; font-size: 0.85rem; color: #666; margin-bottom: 5px;">
                        <span>⏱️ Duration: {r.get('duration_seconds', 0):.1f}s</span>
                        <span style="color: {score_color}; font-weight: bold;">📊 Score: {q_score}/100</span>
                    </div>
                    <div style="font-size: 0.8rem; color: #888; padding: 5px; background: #f0f0f0; border-radius: 4px;">
                        <strong>Evaluation:</strong> {feedback[:100] if feedback else 'No detailed evaluation'}
                        {f'<br><strong>Status:</strong> {rec_text}' if rec_text else ''}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    # ========== DISPLAY DIRECT INTERVIEWS (from recordings folder) ==========
    for candidate_folder in candidate_folders:
        if selected_candidate != "All Candidates" and candidate_folder.name != selected_candidate:
            continue
        
        qa_file = candidate_folder / "interview_qa.json"
        
        try:
            with open(qa_file, 'r', encoding='utf-8') as f:
                interview_data = json.load(f)
        except Exception as e:
            st.error(f"Error loading data for {candidate_folder.name}: {e}")
            continue
        
        # Calculate metrics
        questions = interview_data.get('questions_answers', [])
        total_questions = len(questions)
        answered = sum(1 for q in questions if q.get('answer', '').strip())
        total_duration = sum(q.get('duration_seconds', 0) for q in questions)
        
        # Get video files
        video_files = list(candidate_folder.glob("*.webm")) + list(candidate_folder.glob("*.mp4"))
        
        # Calculate score using content-based evaluation
        response_scores = []
        question_evals = []
        
        try:
            from answer_evaluator import AnswerEvaluator
            evaluator = AnswerEvaluator()
            use_content_scoring = True
        except ImportError:
            evaluator = None
            use_content_scoring = False
        
        for q in questions:
            question_text = q.get('question', '')
            answer = q.get('answer', '').strip()
            
            if use_content_scoring and evaluator:
                # Real content-based evaluation
                eval_result = evaluator.evaluate_answer(question_text, answer)
                score = eval_result['total_score']
                question_evals.append(eval_result)
            else:
                # Fallback to length-based
                if not answer:
                    score = 0
                elif len(answer) < 20:
                    score = 30
                elif len(answer) < 50:
                    score = 50
                elif len(answer) < 100:
                    score = 70
                else:
                    score = 90
                question_evals.append({'total_score': score, 'feedback': 'Length-based scoring'})
            
            response_scores.append(score)
        
        avg_score = sum(response_scores) / len(response_scores) if response_scores else 0
        completion_rate = (answered / total_questions * 100) if total_questions > 0 else 0
        
        # Overall score (weighted: 70% content, 30% completion)
        overall_score = avg_score * 0.7 + completion_rate * 0.3
        
        # Recommendation
        if overall_score >= 75:
            recommendation = "✅ Strong Hire"
            rec_color = "#10b981"
        elif overall_score >= 60:
            recommendation = "👍 Hire"
            rec_color = "#3b82f6"
        elif overall_score >= 45:
            recommendation = "🤔 Consider"
            rec_color = "#f59e0b"
        else:
            recommendation = "❌ Do Not Hire"
            rec_color = "#ef4444"
        
        # Candidate Card
        with st.expander(f"👤 {interview_data.get('candidate_name', 'Unknown')} - {interview_data.get('role', 'N/A')} ({recommendation})", expanded=(selected_candidate != "All Candidates")):
            
            # Header row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Questions", f"{answered}/{total_questions}")
            with col2:
                st.metric("Completion", f"{completion_rate:.0f}%")
            with col3:
                st.metric("Duration", f"{total_duration:.1f}s")
            with col4:
                st.metric("Score", f"{overall_score:.0f}/100")
            
            st.markdown(f"""
            <div style="background-color: {rec_color}20; border-left: 4px solid {rec_color}; padding: 10px; margin: 10px 0; border-radius: 4px;">
                <strong>Recommendation:</strong> {recommendation}
            </div>
            """, unsafe_allow_html=True)
            
            # Candidate Info
            st.markdown("#### 📋 Interview Details")
            info_col1, info_col2, info_col3 = st.columns(3)
            
            with info_col1:
                st.write(f"**Candidate ID:** {interview_data.get('candidate_id', 'N/A')}")
                st.write(f"**Name:** {interview_data.get('candidate_name', 'N/A')}")
            with info_col2:
                st.write(f"**Role:** {interview_data.get('role', 'N/A')}")
                st.write(f"**Department:** {interview_data.get('department', 'N/A')}")
            with info_col3:
                st.write(f"**Interview Type:** {interview_data.get('interview_type', 'N/A')}")
                st.write(f"**Date:** {interview_data.get('interview_date', 'N/A')}")
            
            st.divider()
            
            # Questions and Answers with Content-Based Evaluation
            st.markdown("#### 📝 Questions & Answers (Content-Based Scoring)")
            
            for i, q in enumerate(questions):
                q_score = response_scores[i] if i < len(response_scores) else 0
                q_eval = question_evals[i] if i < len(question_evals) else {}
                score_color = "#10b981" if q_score >= 60 else "#f59e0b" if q_score >= 40 else "#ef4444"
                
                # Get feedback from evaluation
                feedback = q_eval.get('feedback', '')
                recommendation = q_eval.get('recommendation', '')
                
                answer_text = q.get('answer', '').strip() or '<em style="color: #999;">No response recorded</em>'
                
                st.markdown(f"""
                <div style="background: #f8f9fa; padding: 15px; border-radius: 8px; margin-bottom: 15px; border-left: 4px solid {score_color};">
                    <div style="font-weight: 600; color: #333; margin-bottom: 8px;">
                        Q{q['question_number']}: {q['question']}
                    </div>
                    <div style="background: white; padding: 10px; border-radius: 4px; margin-bottom: 8px; color: #555;">
                        <strong>Answer:</strong> {answer_text}
                    </div>
                    <div style="display: flex; gap: 20px; font-size: 0.85rem; color: #666; margin-bottom: 5px;">
                        <span>⏱️ Duration: {q.get('duration_seconds', 0):.1f}s</span>
                        <span style="color: {score_color}; font-weight: bold;">📊 Score: {q_score}/100</span>
                    </div>
                    <div style="font-size: 0.8rem; color: #888; padding: 5px; background: #f0f0f0; border-radius: 4px;">
                        <strong>Evaluation:</strong> {feedback[:100] if feedback else 'No detailed evaluation'}
                        {f'<br><strong>Status:</strong> {recommendation}' if recommendation else ''}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Video files
            if video_files:
                st.divider()
                st.markdown("#### 📹 Video Recordings")
                
                video_cols = st.columns(min(3, len(video_files)))
                
                for i, video_file in enumerate(video_files):
                    with video_cols[i % 3]:
                        st.write(f"**{video_file.name}**")
                        file_size = video_file.stat().st_size / (1024 * 1024)
                        st.caption(f"Size: {file_size:.2f} MB")
                        
                        # Video player
                        try:
                            with open(video_file, 'rb') as vf:
                                video_bytes = vf.read()
                                st.video(video_bytes)
                        except Exception as e:
                            st.warning(f"Cannot play video: {e}")
                        
                        # Download button
                        with open(video_file, 'rb') as vf:
                            st.download_button(
                                label=f"📥 Download",
                                data=vf.read(),
                                file_name=video_file.name,
                                mime="video/webm",
                                key=f"download_{candidate_folder.name}_{video_file.name}"
                            )
    
    st.divider()
    
    # Generate Report Button
    st.markdown("#### 📊 Generate Evaluation Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📄 Generate Console Report", type="primary", use_container_width=True):
            st.info("Run this command in terminal to generate a detailed report:")
            st.code("python evaluate_interviews.py", language="bash")
    
    with col2:
        if st.button("🌐 Generate HTML Report", type="secondary", use_container_width=True):
            try:
                from evaluate_interviews import InterviewEvaluator
                evaluator = InterviewEvaluator()
                report = evaluator.generate_report()
                if report:
                    output_path = evaluator.save_html_report(report, "interview_report.html")
                    st.success(f"✅ HTML Report generated: {output_path}")
                    
                    # Provide download
                    with open(output_path, 'r', encoding='utf-8') as f:
                        html_content = f.read()
                    st.download_button(
                        label="📥 Download HTML Report",
                        data=html_content,
                        file_name="interview_report.html",
                        mime="text/html"
                    )
            except Exception as e:
                st.error(f"Error generating report: {e}")

def show_data_management(df):
    st.header("Data Management")

    tab1, tab2, tab3 = st.tabs(["📤 Upload Data", "📊 Current Dataset", "📥 Download"])

    with tab1:
        st.subheader("Upload Interview Data")

        st.info("""
        Upload your Hire Sense interview data in CSV or Excel format. The file should contain the following columns:

        - Candidate ID
        - Interview Date
        - Department
        - Role
        - Communication Score (0-100)
        - Technical Score (0-100)
        - Problem Solving Score (0-100)
        - Domain Knowledge Score (0-100)
        - Cultural Fit Score (0-100)
        - Response Clarity (0-10)
        - Sentiment Score (-1 to 1)
        - Interview Duration (minutes)
        - Average Response Time (seconds)
        - Hired (0 or 1)
        - Tenure (months)
        - Successful (0 or 1)
        """)

        uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx'])

        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    uploaded_df = pd.read_csv(uploaded_file)
                else:
                    uploaded_df = pd.read_excel(uploaded_file)

                st.success(f"File uploaded successfully! {len(uploaded_df)} records loaded.")
                st.dataframe(uploaded_df.head(10), use_container_width=True)

                if st.button("Use This Data for Analysis"):
                    st.session_state['custom_data'] = uploaded_df
                    st.success("Data loaded! Navigate to other pages to see analysis with your data.")

            except Exception as e:
                st.error(f"Error loading file: {str(e)}")

    with tab2:
        st.subheader("Current Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Date Range", f"{df['interview_date'].min()} to {df['interview_date'].max()}")
        with col3:
            st.metric("Departments", len(df['department'].unique()))

        st.divider()

        st.subheader("Data Preview")
        st.dataframe(df.head(20), use_container_width=True, height=400)

        st.divider()

        st.subheader("Data Statistics")

        st.dataframe(df.describe(), use_container_width=True)

    with tab3:
        st.subheader("Download Data & Reports")

        st.write("**CSV Downloads**")
        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label="📥 Download Full Dataset (CSV)",
                data=df.to_csv(index=False).encode('utf-8'),
                file_name=f"hiresense_data_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

        with col2:
            feature_cols = get_feature_columns()
            model_result = train_predictive_model(df)
            success_probs = model_result['model'].predict_proba(df[feature_cols])
            df_with_predictions = df.copy()
            df_with_predictions['success_percentage'] = (success_probs * 100).round(2)
            df_with_predictions['predicted_success_probability'] = success_probs

            st.download_button(
                label="📥 Download with Predictions (CSV)",
                data=df_with_predictions.to_csv(index=False).encode('utf-8'),
                file_name=f"hiresense_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

        st.divider()

        st.write("**PDF Reports**")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Individual Candidate Report**")
            candidate_id_pdf = st.selectbox(
                "Select candidate for PDF report",
                df['candidate_id'].tolist(),
                key="pdf_candidate_select"
            )

            if st.button("Generate PDF Report", key="gen_individual_pdf"):
                candidate_row = df_with_predictions[df_with_predictions['candidate_id'] == candidate_id_pdf].iloc[0]
                feature_importance = model_result['model'].get_feature_importance()

                pdf_buffer = create_candidate_report_pdf(candidate_row, model_result['model'], feature_importance)

                st.download_button(
                    label="📄 Download Candidate PDF Report",
                    data=pdf_buffer,
                    file_name=f"candidate_{candidate_id_pdf}_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                    key="download_individual_pdf"
                )

        with col2:
            st.write("**Batch Report (Top Candidates)**")
            top_n_pdf = st.number_input("Number of top candidates", min_value=5, max_value=50, value=20, key="pdf_batch_n")

            if st.button("Generate Batch PDF Report", key="gen_batch_pdf"):
                top_candidates = df_with_predictions.nlargest(top_n_pdf, 'success_percentage')
                feature_importance = model_result['model'].get_feature_importance()

                pdf_buffer = create_batch_report_pdf(top_candidates, model_result['model'], feature_importance)

                st.download_button(
                    label="📄 Download Batch PDF Report",
                    data=pdf_buffer,
                    file_name=f"top_candidates_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                    key="download_batch_pdf"
                )

        st.divider()

        st.info("""
        **Export Options:**
        - **CSV Full Dataset**: Complete interview data with all features
        - **CSV with Predictions**: Dataset enhanced with ML-predicted success probabilities
        - **PDF Individual Report**: Comprehensive candidate evaluation report with scores and recommendations
        - **PDF Batch Report**: Top candidates summary with comparative analytics

        Use these exports for further analysis, reporting, or integration with other tools.
        """)

def show_high_potential_alerts(df, model):
    st.header("High-Potential Candidate Alerts")

    st.write("""
    This page highlights candidates who exceed success probability thresholds, 
    helping recruiters prioritize top talent and make quick hiring decisions.
    """)

    feature_cols = get_feature_columns()
    df_predict = df.copy()
    success_probs = model.predict_proba(df_predict[feature_cols])
    df_predict['success_probability'] = success_probs
    df_predict['success_percentage'] = (success_probs * 100).round(2)

    col1, col2, col3 = st.columns(3)

    with col1:
        threshold = st.slider("Success Threshold (%)", 50, 95, 75, 5)

    with col2:
        dept_filter = st.multiselect(
            "Filter by Department",
            options=['All'] + sorted(df['department'].unique().tolist()),
            default=['All']
        )

    with col3:
        status_filter = st.selectbox(
            "Hiring Status",
            ["All Candidates", "Not Yet Hired", "Already Hired"]
        )

    df_filtered = df_predict.copy()

    if 'All' not in dept_filter and len(dept_filter) > 0:
        df_filtered = df_filtered[df_filtered['department'].isin(dept_filter)]

    if status_filter == "Not Yet Hired":
        df_filtered = df_filtered[df_filtered['hired'] == 0]
    elif status_filter == "Already Hired":
        df_filtered = df_filtered[df_filtered['hired'] == 1]

    high_potential = df_filtered[df_filtered['success_percentage'] >= threshold].sort_values('success_percentage', ascending=False)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("High-Potential Candidates", len(high_potential), help=f"Candidates with ≥{threshold}% success probability")

    with col2:
        strong_hires = len(high_potential[high_potential['success_percentage'] >= 75])
        st.metric("Strong Hires (≥75%)", strong_hires)

    with col3:
        not_hired = len(high_potential[high_potential['hired'] == 0])
        st.metric("Not Yet Hired", not_hired, help="High-potential candidates still available")

    with col4:
        avg_score = high_potential['overall_score'].mean() if len(high_potential) > 0 else 0
        st.metric("Avg Overall Score", f"{avg_score:.1f}")

    st.divider()

    if len(high_potential) == 0:
        st.warning(f"No candidates found with success probability ≥ {threshold}%")
    else:
        st.subheader(f"High-Potential Candidates (≥{threshold}%)")

        display_df = high_potential[[
            'candidate_id', 'role', 'department', 'overall_score', 
            'success_percentage', 'hired', 'interview_date'
        ]].copy()

        display_df['Status'] = display_df['hired'].apply(
            lambda x: '✅ Hired' if x == 1 else '⏳ Available'
        )

        display_df['Priority'] = display_df['success_percentage'].apply(
            lambda x: '🔴 Critical (≥90%)' if x >= 90
            else '🟠 High (≥80%)' if x >= 80
            else '🟡 Medium (≥75%)' if x >= 75
            else '🟢 Good'
        )

        final_df = display_df[[
            'candidate_id', 'role', 'department', 'overall_score', 
            'success_percentage', 'Priority', 'Status', 'interview_date'
        ]].copy()

        final_df.columns = [
            'Candidate ID', 'Role', 'Department', 'Overall Score',
            'Success %', 'Priority', 'Status', 'Interview Date'
        ]

        st.dataframe(final_df, use_container_width=True, height=400, hide_index=True)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Priority Distribution")

            priority_counts = final_df['Priority'].value_counts()

            fig = go.Figure(data=[go.Pie(
                labels=priority_counts.index,
                values=priority_counts.values,
                hole=0.4,
                marker=dict(colors=['#ef4444', '#f59e0b', '#eab308', '#10b981'])
            )])

            fig.update_layout(
                title="Candidates by Priority Level",
                height=350
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Department Breakdown")

            dept_counts = high_potential['department'].value_counts().head(8)

            fig = px.bar(
                x=dept_counts.values,
                y=dept_counts.index,
                orientation='h',
                title="High-Potential Candidates by Department",
                labels={'x': 'Count', 'y': 'Department'},
                color=dept_counts.values,
                color_continuous_scale='Viridis'
            )

            fig.update_layout(height=350, showlegend=False)

            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("Alert Settings")

        col1, col2 = st.columns(2)

        with col1:
            st.info("""
            **Recommended Actions:**
            - 🔴 Critical (≥90%): Schedule final interview immediately
            - 🟠 High (≥80%): Fast-track through hiring process
            - 🟡 Medium (≥75%): Prioritize for next interview round
            - 🟢 Good: Include in regular interview schedule
            """)

        with col2:
            st.success("""
            **Quick Export:**
            Download this high-potential list for sharing with your hiring team.
            """)

            csv_data = final_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download High-Potential List (CSV)",
                data=csv_data,
                file_name=f"high_potential_candidates_{threshold}pct_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

def show_recruiter_tracking(df, model):
    st.header("Recruiter Decision Tracking")

    st.write("""
    Track hiring decisions, measure time-to-hire, and analyze recruiter effectiveness 
    with predictive analytics.
    """)

    feature_cols = get_feature_columns()
    df_predict = df.copy()
    success_probs = model.predict_proba(df_predict[feature_cols])
    df_predict['success_probability'] = success_probs
    df_predict['success_percentage'] = (success_probs * 100).round(2)
    df_predict['model_recommendation'] = df_predict['success_percentage'].apply(
        lambda x: 'Hire' if x >= 60 else 'Do Not Hire'
    )
    df_predict['actual_decision'] = df_predict['hired'].apply(
        lambda x: 'Hired' if x == 1 else 'Not Hired'
    )

    df_predict['interview_date'] = pd.to_datetime(df_predict['interview_date'])
    df_predict['days_since_interview'] = (datetime.now() - df_predict['interview_date']).dt.days

    col1, col2, col3, col4 = st.columns(4)

    hired_df = df_predict[df_predict['hired'] == 1]
    avg_time_to_hire = hired_df['days_since_interview'].mean() if len(hired_df) > 0 else 0

    model_hire = len(df_predict[df_predict['model_recommendation'] == 'Hire'])
    actual_hire = len(df_predict[df_predict['actual_decision'] == 'Hired'])

    correct_decisions = len(df_predict[
        ((df_predict['model_recommendation'] == 'Hire') & (df_predict['hired'] == 1)) |
        ((df_predict['model_recommendation'] == 'Do Not Hire') & (df_predict['hired'] == 0))
    ])
    decision_accuracy = (correct_decisions / len(df_predict) * 100) if len(df_predict) > 0 else 0

    with col1:
        st.metric("Avg Time to Hire", f"{avg_time_to_hire:.0f} days")

    with col2:
        st.metric("Decision Accuracy", f"{decision_accuracy:.1f}%", help="Agreement with model recommendations")

    with col3:
        st.metric("Model Recommended", model_hire)

    with col4:
        st.metric("Actually Hired", actual_hire)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Hiring Velocity Over Time")

        df_predict['interview_month'] = df_predict['interview_date'].dt.to_period('M').astype(str)
        monthly_hires = df_predict.groupby('interview_month').agg({
            'hired': 'sum',
            'candidate_id': 'count'
        }).reset_index()
        monthly_hires.columns = ['month', 'hired', 'total']
        monthly_hires['hire_rate'] = (monthly_hires['hired'] / monthly_hires['total'] * 100).round(1)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=monthly_hires['month'],
            y=monthly_hires['hired'],
            mode='lines+markers',
            name='Hires',
            line=dict(color='#10b981', width=3),
            marker=dict(size=8)
        ))

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Number of Hires",
            height=350,
            hovermode='x unified'
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Model vs Actual Decisions")

        decision_matrix = pd.crosstab(
            df_predict['model_recommendation'],
            df_predict['actual_decision']
        )

        fig = go.Figure(data=go.Heatmap(
            z=decision_matrix.values,
            x=decision_matrix.columns,
            y=decision_matrix.index,
            colorscale='Blues',
            text=decision_matrix.values,
            texttemplate='%{text}',
            textfont={"size": 16}
        ))

        fig.update_layout(
            title="Decision Alignment Matrix",
            xaxis_title="Actual Decision",
            yaxis_title="Model Recommendation",
            height=350
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Success Rate by Decision Type")

        hired_with_model = df_predict[
            (df_predict['hired'] == 1) & (df_predict['model_recommendation'] == 'Hire')
        ]
        hired_against_model = df_predict[
            (df_predict['hired'] == 1) & (df_predict['model_recommendation'] == 'Do Not Hire')
        ]

        success_with = (hired_with_model['successful'].sum() / len(hired_with_model) * 100) if len(hired_with_model) > 0 else 0
        success_against = (hired_against_model['successful'].sum() / len(hired_against_model) * 100) if len(hired_against_model) > 0 else 0

        decision_data = pd.DataFrame({
            'Decision Type': ['Aligned with Model', 'Against Model'],
            'Success Rate': [success_with, success_against],
            'Count': [len(hired_with_model), len(hired_against_model)]
        })

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=decision_data['Decision Type'],
            y=decision_data['Success Rate'],
            marker_color=['#10b981', '#ef4444'],
            text=[f"{rate:.1f}%<br>({count} hires)" for rate, count in zip(decision_data['Success Rate'], decision_data['Count'])],
            textposition='auto'
        ))

        fig.update_layout(
            title="Success Rate: Model-Aligned vs Model-Opposed Hires",
            yaxis_title="Success Rate (%)",
            height=350,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Time-to-Hire Distribution")

        fig = px.histogram(
            hired_df,
            x='days_since_interview',
            nbins=20,
            title="Distribution of Time to Hire",
            labels={'days_since_interview': 'Days Since Interview', 'count': 'Number of Hires'},
            color_discrete_sequence=['#667eea']
        )

        fig.update_layout(
            xaxis_title="Days Since Interview",
            yaxis_title="Count",
            height=350
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Detailed Tracking Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.info(f"""
        **Key Findings:**
        - {correct_decisions} out of {len(df_predict)} decisions ({decision_accuracy:.1f}%) aligned with model recommendations
        - Candidates hired with model agreement have {success_with:.1f}% success rate
        - Candidates hired against model have {success_against:.1f}% success rate
        - Average time from interview to hire: {avg_time_to_hire:.0f} days
        """)

    with col2:
        improvement_potential = decision_accuracy

        if improvement_potential < 70:
            color = "error"
            msg = "Consider following model recommendations more closely"
        elif improvement_potential < 85:
            color = "warning"
            msg = "Good alignment, room for improvement"
        else:
            color = "success"
            msg = "Excellent alignment with predictive analytics"

        if color == "error":
            st.error(f"**Recommendation:** {msg}")
        elif color == "warning":
            st.warning(f"**Recommendation:** {msg}")
        else:
            st.success(f"**Recommendation:** {msg}")

def show_model_comparison(df):
    st.header("Advanced ML Model Comparison")

    st.write("""
    Compare different machine learning models to find the best predictor for candidate success.
    This page allows you to evaluate Random Forest vs Logistic Regression and retrain models with updated data.
    """)

    feature_cols = get_feature_columns()

    with st.spinner("Training models..."):
        rf_result = train_model(df, feature_cols, target_column='successful', model_type='random_forest')
        lr_result = train_model(df, feature_cols, target_column='successful', model_type='logistic_regression')

    st.success("Models trained successfully!")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌲 Random Forest")
        st.metric("ROC AUC Score", f"{rf_result['test_metrics']['roc_auc']:.2%}")
        st.metric("Accuracy", f"{rf_result['test_metrics']['accuracy']:.2%}")
        st.metric("F1 Score", f"{rf_result['test_metrics']['f1_score']:.2%}")

    with col2:
        st.subheader("📈 Logistic Regression")
        st.metric("ROC AUC Score", f"{lr_result['test_metrics']['roc_auc']:.2%}")
        st.metric("Accuracy", f"{lr_result['test_metrics']['accuracy']:.2%}")
        st.metric("F1 Score", f"{lr_result['test_metrics']['f1_score']:.2%}")

    st.divider()

    st.subheader("Model Performance Comparison")

    comparison_metrics = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC'],
        'Random Forest': [
            rf_result['test_metrics']['accuracy'],
            rf_result['test_metrics']['precision'],
            rf_result['test_metrics']['recall'],
            rf_result['test_metrics']['f1_score'],
            rf_result['test_metrics']['roc_auc']
        ],
        'Logistic Regression': [
            lr_result['test_metrics']['accuracy'],
            lr_result['test_metrics']['precision'],
            lr_result['test_metrics']['recall'],
            lr_result['test_metrics']['f1_score'],
            lr_result['test_metrics']['roc_auc']
        ]
    })

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name='Random Forest',
        x=comparison_metrics['Metric'],
        y=comparison_metrics['Random Forest'],
        marker_color='#667eea'
    ))

    fig.add_trace(go.Bar(
        name='Logistic Regression',
        x=comparison_metrics['Metric'],
        y=comparison_metrics['Logistic Regression'],
        marker_color='#764ba2'
    ))

    fig.update_layout(
        title="Test Set Performance Comparison",
        xaxis_title="Metric",
        yaxis_title="Score",
        barmode='group',
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Feature Importance Comparison")

        rf_importance = rf_result['model'].get_feature_importance().head(8)
        lr_importance = lr_result['model'].get_feature_importance().head(8)

        importance_comparison = pd.DataFrame({
            'Feature': rf_importance['feature'],
            'Random Forest': rf_importance['importance'].values,
            'Logistic Regression': [
                lr_importance[lr_importance['feature'] == f]['importance'].values[0] 
                if f in lr_importance['feature'].values else 0
                for f in rf_importance['feature']
            ]
        })

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name='Random Forest',
            y=importance_comparison['Feature'],
            x=importance_comparison['Random Forest'],
            orientation='h',
            marker_color='#667eea'
        ))

        fig.add_trace(go.Bar(
            name='Logistic Regression',
            y=importance_comparison['Feature'],
            x=importance_comparison['Logistic Regression'],
            orientation='h',
            marker_color='#764ba2'
        ))

        fig.update_layout(
            title="Top 8 Feature Importance",
            xaxis_title="Importance",
            yaxis_title="",
            barmode='group',
            height=400,
            yaxis={'categoryorder': 'total ascending'}
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Prediction Distribution")

        rf_probs = rf_result['model'].predict_proba(rf_result['X_test'])
        lr_probs = lr_result['model'].predict_proba(lr_result['X_test'])

        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=rf_probs,
            name='Random Forest',
            opacity=0.7,
            marker_color='#667eea',
            nbinsx=30
        ))

        fig.add_trace(go.Histogram(
            x=lr_probs,
            name='Logistic Regression',
            opacity=0.7,
            marker_color='#764ba2',
            nbinsx=30
        ))

        fig.update_layout(
            title="Predicted Probability Distribution",
            xaxis_title="Predicted Success Probability",
            yaxis_title="Count",
            barmode='overlay',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Model Recommendations")

    col1, col2 = st.columns(2)

    with col1:
        rf_roc = rf_result['test_metrics']['roc_auc']
        lr_roc = lr_result['test_metrics']['roc_auc']

        if rf_roc > lr_roc:
            winner = "Random Forest"
            advantage = (rf_roc - lr_roc) * 100
            st.success(f"""
            **Recommended Model: Random Forest**

            Random Forest outperforms Logistic Regression with a {advantage:.1f}% higher ROC AUC score.

            **Advantages:**
            - Better handling of non-linear relationships
            - More robust to outliers
            - Provides feature importance rankings
            - Generally better accuracy for complex patterns
            """)
        else:
            winner = "Logistic Regression"
            advantage = (lr_roc - rf_roc) * 100
            st.success(f"""
            **Recommended Model: Logistic Regression**

            Logistic Regression outperforms Random Forest with a {advantage:.1f}% higher ROC AUC score.

            **Advantages:**
            - More interpretable coefficients
            - Faster training and prediction
            - Better for linear relationships
            - Lower computational requirements
            """)

    with col2:
        st.info("""
        **Model Retraining:**

        To retrain models with new data:
        1. Upload new interview data via Data Management page
        2. Return to this page to see updated model performance
        3. Models automatically retrain with the latest data

        **When to Retrain:**
        - After collecting 50+ new candidate records
        - When hiring patterns change
        - Quarterly review of model performance
        - After major organizational changes
        """)

    st.divider()

    st.subheader("Detailed Performance Metrics")

    metrics_table = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC'],
        'Random Forest (Train)': [
            rf_result['train_metrics']['accuracy'],
            rf_result['train_metrics']['precision'],
            rf_result['train_metrics']['recall'],
            rf_result['train_metrics']['f1_score'],
            rf_result['train_metrics']['roc_auc']
        ],
        'Random Forest (Test)': [
            rf_result['test_metrics']['accuracy'],
            rf_result['test_metrics']['precision'],
            rf_result['test_metrics']['recall'],
            rf_result['test_metrics']['f1_score'],
            rf_result['test_metrics']['roc_auc']
        ],
        'Logistic Reg (Train)': [
            lr_result['train_metrics']['accuracy'],
            lr_result['train_metrics']['precision'],
            lr_result['train_metrics']['recall'],
            lr_result['train_metrics']['f1_score'],
            lr_result['train_metrics']['roc_auc']
        ],
        'Logistic Reg (Test)': [
            lr_result['test_metrics']['accuracy'],
            lr_result['test_metrics']['precision'],
            lr_result['test_metrics']['recall'],
            lr_result['test_metrics']['f1_score'],
            lr_result['test_metrics']['roc_auc']
        ]
    })

    metrics_table_display = metrics_table.copy()
    for col in metrics_table_display.columns[1:]:
        metrics_table_display[col] = metrics_table_display[col].apply(lambda x: f"{x:.2%}")

    st.dataframe(metrics_table_display, use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()