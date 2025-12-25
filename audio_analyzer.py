
import speech_recognition as sr
import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_silence
import io
import json
from datetime import datetime

class AudioAnalyzer:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.total_speech_time = 0
        self.total_silence_time = 0
        self.words_per_minute = 0
        self.transcriptions = []
        self.filler_words = ['um', 'uh', 'like', 'you know', 'basically', 'actually', 'literally']
        self.filler_count = 0
        
    def analyze_audio_segment(self, audio_data):
        """Analyze audio segment for speech metrics"""
        try:
            # Convert to AudioSegment
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_data), format="wav")
            
            # Detect silence
            silence_ranges = detect_silence(
                audio_segment,
                min_silence_len=500,  # 500ms
                silence_thresh=-40  # dB
            )
            
            silence_duration = sum(end - start for start, end in silence_ranges)
            speech_duration = len(audio_segment) - silence_duration
            
            self.total_speech_time += speech_duration / 1000  # Convert to seconds
            self.total_silence_time += silence_duration / 1000
            
            # Speech to text
            with sr.AudioFile(io.BytesIO(audio_data)) as source:
                audio = self.recognizer.record(source)
                try:
                    text = self.recognizer.recognize_google(audio)
                    self.transcriptions.append({
                        'timestamp': datetime.now().isoformat(),
                        'text': text
                    })
                    
                    # Count filler words
                    text_lower = text.lower()
                    for filler in self.filler_words:
                        self.filler_count += text_lower.count(filler)
                    
                    # Calculate WPM
                    word_count = len(text.split())
                    if self.total_speech_time > 0:
                        self.words_per_minute = (word_count / self.total_speech_time) * 60
                    
                    return {
                        'text': text,
                        'word_count': word_count,
                        'filler_words_detected': self.filler_count,
                        'speech_duration': speech_duration / 1000
                    }
                except sr.UnknownValueError:
                    return {'error': 'Could not understand audio'}
                except sr.RequestError as e:
                    return {'error': f'API error: {str(e)}'}
                    
        except Exception as e:
            return {'error': str(e)}
    
    def calculate_speech_metrics(self):
        """Calculate comprehensive speech metrics"""
        total_time = self.total_speech_time + self.total_silence_time
        
        return {
            'total_speech_time': round(self.total_speech_time, 2),
            'total_silence_time': round(self.total_silence_time, 2),
            'speech_to_silence_ratio': round(self.total_speech_time / max(self.total_silence_time, 1), 2),
            'words_per_minute': round(self.words_per_minute, 2),
            'filler_word_count': self.filler_count,
            'articulation_score': self._calculate_articulation_score(),
            'transcriptions': self.transcriptions
        }
    
    def _calculate_articulation_score(self):
        """Calculate articulation score based on filler words and speech patterns"""
        # Base score
        score = 100
        
        # Penalize for excessive filler words
        if self.total_speech_time > 0:
            filler_rate = (self.filler_count / self.total_speech_time) * 60  # per minute
            score -= min(filler_rate * 5, 30)  # Max 30 point deduction
        
        # Penalize for extreme WPM (too fast or too slow)
        if self.words_per_minute < 100:
            score -= (100 - self.words_per_minute) * 0.2
        elif self.words_per_minute > 180:
            score -= (self.words_per_minute - 180) * 0.2
        
        return max(0, min(100, round(score, 2)))
