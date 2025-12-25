"""
Interview Manager
==================
Manages interview creation, question selection, and shareable links.
"""

import json
import os
import uuid
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional


class InterviewManager:
    """Manage interview creation, configuration, and candidate access."""
    
    def __init__(self, data_dir="interview_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.interviews_file = self.data_dir / "interviews.json"
        self.custom_questions_file = self.data_dir / "custom_questions.json"
        
        self.interviews = self._load_interviews()
        self.custom_questions = self._load_custom_questions()
        
        # Default question bank
        self.question_bank = {
            'technical': [
                "Explain the difference between supervised and unsupervised learning.",
                "What is your experience with cloud platforms like AWS or Azure?",
                "How do you approach debugging a complex production issue?",
                "Describe a challenging technical problem you solved recently.",
                "What is your understanding of microservices architecture?",
                "Explain RESTful API design principles.",
                "What are the SOLID principles in object-oriented programming?",
                "How would you optimize a slow database query?",
                "Explain the concept of containerization and Docker.",
                "What is CI/CD and why is it important?"
            ],
            'behavioral': [
                "Tell me about a time you had to work with a difficult team member.",
                "Describe a situation where you had to meet a tight deadline.",
                "How do you prioritize tasks when working on multiple projects?",
                "Tell me about a time you failed and what you learned from it.",
                "Describe your ideal work environment.",
                "How do you handle constructive criticism?",
                "Tell me about a time you showed leadership.",
                "Describe a situation where you had to adapt to change quickly.",
                "How do you handle stress and pressure?",
                "Tell me about your greatest professional achievement."
            ],
            'problem_solving': [
                "How would you design a system to handle 1 million concurrent users?",
                "If you could improve one thing about our product, what would it be?",
                "Walk me through your approach to learning a new technology.",
                "How do you handle conflicting priorities from different stakeholders?",
                "Describe how you would optimize a slow-performing database query.",
                "How would you troubleshoot a production outage?",
                "Design a URL shortening service.",
                "How would you scale a web application?",
                "Explain your problem-solving methodology.",
                "How do you approach technical debt?"
            ],
            'cultural_fit': [
                "What motivates you to do your best work?",
                "How do you handle feedback and criticism?",
                "What are your long-term career goals?",
                "Why are you interested in this position?",
                "How do you stay updated with industry trends?",
                "What is your preferred working style?",
                "How do you maintain work-life balance?",
                "What values are most important to you in a workplace?",
                "Describe your ideal manager.",
                "Where do you see yourself in 5 years?"
            ]
        }
    
    def _load_interviews(self) -> Dict:
        """Load existing interviews from file."""
        if self.interviews_file.exists():
            try:
                with open(self.interviews_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save_interviews(self):
        """Save interviews to file."""
        with open(self.interviews_file, 'w', encoding='utf-8') as f:
            json.dump(self.interviews, f, indent=2, ensure_ascii=False)
    
    def _load_custom_questions(self) -> List[Dict]:
        """Load custom questions from file."""
        if self.custom_questions_file.exists():
            try:
                with open(self.custom_questions_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return []
        return []
    
    def _save_custom_questions(self):
        """Save custom questions to file."""
        with open(self.custom_questions_file, 'w', encoding='utf-8') as f:
            json.dump(self.custom_questions, f, indent=2, ensure_ascii=False)
    
    def generate_interview_id(self) -> str:
        """Generate a unique interview ID."""
        return str(uuid.uuid4())[:8].upper()
    
    def generate_access_code(self) -> str:
        """Generate a secure access code for candidate."""
        return hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:12].upper()
    
    def get_all_questions(self, category: str = None) -> List[str]:
        """Get all questions, optionally filtered by category."""
        if category and category in self.question_bank:
            return self.question_bank[category]
        
        all_questions = []
        for cat_questions in self.question_bank.values():
            all_questions.extend(cat_questions)
        
        # Add custom questions
        for cq in self.custom_questions:
            all_questions.append(cq['question'])
        
        return all_questions
    
    def get_questions_by_category(self) -> Dict[str, List[str]]:
        """Get all questions organized by category."""
        result = dict(self.question_bank)
        
        # Add custom questions as separate category
        if self.custom_questions:
            result['custom'] = [q['question'] for q in self.custom_questions]
        
        return result
    
    def add_custom_question(self, question: str, category: str = "custom", 
                           created_by: str = "admin") -> Dict:
        """Add a new custom question."""
        custom_q = {
            'id': str(uuid.uuid4())[:8],
            'question': question,
            'category': category,
            'created_by': created_by,
            'created_at': datetime.now().isoformat()
        }
        self.custom_questions.append(custom_q)
        self._save_custom_questions()
        return custom_q
    
    def delete_custom_question(self, question_id: str) -> bool:
        """Delete a custom question."""
        for i, q in enumerate(self.custom_questions):
            if q['id'] == question_id:
                del self.custom_questions[i]
                self._save_custom_questions()
                return True
        return False
    
    def create_interview(self, 
                        candidate_name: str,
                        candidate_email: str,
                        role: str,
                        department: str,
                        interview_type: str,
                        selected_questions: List[str],
                        answer_duration: int = 120,
                        expiry_hours: int = 72,
                        created_by: str = "admin") -> Dict:
        """
        Create a new interview with selected questions and generate access link.
        
        Returns:
            Dict with interview details including access code and link
        """
        interview_id = self.generate_interview_id()
        access_code = self.generate_access_code()
        
        interview = {
            'id': interview_id,
            'access_code': access_code,
            'candidate_name': candidate_name,
            'candidate_email': candidate_email,
            'role': role,
            'department': department,
            'interview_type': interview_type,
            'questions': selected_questions,
            'answer_duration': answer_duration,
            'status': 'pending',  # pending, in_progress, completed, expired
            'created_at': datetime.now().isoformat(),
            'created_by': created_by,
            'expires_at': (datetime.now() + timedelta(hours=expiry_hours)).isoformat(),
            'started_at': None,
            'completed_at': None,
            'responses': []
        }
        
        self.interviews[interview_id] = interview
        self._save_interviews()
        
        return interview
    
    def get_interview(self, interview_id: str) -> Optional[Dict]:
        """Get interview by ID."""
        return self.interviews.get(interview_id)
    
    def get_interview_by_access_code(self, access_code: str) -> Optional[Dict]:
        """Get interview by access code (for candidate access)."""
        for interview in self.interviews.values():
            if interview['access_code'] == access_code:
                return interview
        return None
    
    def validate_access(self, access_code: str) -> tuple:
        """
        Validate candidate access code.
        
        Returns:
            (is_valid, interview_data or error_message)
        """
        interview = self.get_interview_by_access_code(access_code)
        
        if not interview:
            return False, "Invalid access code"
        
        # Check expiry
        expiry = datetime.fromisoformat(interview['expires_at'])
        if datetime.now() > expiry:
            interview['status'] = 'expired'
            self._save_interviews()
            return False, "Interview link has expired"
        
        # Check if already completed
        if interview['status'] == 'completed':
            return False, "Interview has already been completed"
        
        return True, interview
    
    def start_interview(self, interview_id: str) -> bool:
        """Mark interview as started."""
        if interview_id in self.interviews:
            self.interviews[interview_id]['status'] = 'in_progress'
            self.interviews[interview_id]['started_at'] = datetime.now().isoformat()
            self._save_interviews()
            return True
        return False
    
    def save_response(self, interview_id: str, question_number: int, 
                     question: str, answer: str, duration: float) -> bool:
        """Save a candidate response."""
        if interview_id not in self.interviews:
            return False
        
        response = {
            'question_number': question_number,
            'question': question,
            'answer': answer,
            'duration_seconds': duration,
            'timestamp': datetime.now().isoformat()
        }
        
        self.interviews[interview_id]['responses'].append(response)
        self._save_interviews()
        return True
    
    def complete_interview(self, interview_id: str) -> bool:
        """Mark interview as completed."""
        if interview_id in self.interviews:
            self.interviews[interview_id]['status'] = 'completed'
            self.interviews[interview_id]['completed_at'] = datetime.now().isoformat()
            self._save_interviews()
            return True
        return False
    
    def get_all_interviews(self, status: str = None) -> List[Dict]:
        """Get all interviews, optionally filtered by status."""
        interviews = list(self.interviews.values())
        
        if status:
            interviews = [i for i in interviews if i['status'] == status]
        
        # Sort by created_at descending
        interviews.sort(key=lambda x: x['created_at'], reverse=True)
        
        return interviews
    
    def get_interview_link(self, interview_id: str, base_url: str = "http://localhost:8501") -> str:
        """Generate the candidate interview link."""
        interview = self.get_interview(interview_id)
        if interview:
            return f"{base_url}?interview={interview['access_code']}"
        return ""
    
    def delete_interview(self, interview_id: str) -> bool:
        """Delete an interview."""
        if interview_id in self.interviews:
            del self.interviews[interview_id]
            self._save_interviews()
            return True
        return False


# Singleton instance
_manager_instance = None

def get_interview_manager() -> InterviewManager:
    """Get the singleton InterviewManager instance."""
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = InterviewManager()
    return _manager_instance

