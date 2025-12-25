
import random
from datetime import datetime

class InterviewQuestionBank:
    def __init__(self):
        self.questions = {
            'technical': [
                "Explain the difference between supervised and unsupervised learning.",
                "What is your experience with cloud platforms like AWS or Azure?",
                "How do you approach debugging a complex production issue?",
                "Describe a challenging technical problem you solved recently.",
                "What is your understanding of microservices architecture?"
            ],
            'behavioral': [
                "Tell me about a time you had to work with a difficult team member.",
                "Describe a situation where you had to meet a tight deadline.",
                "How do you prioritize tasks when working on multiple projects?",
                "Tell me about a time you failed and what you learned from it.",
                "Describe your ideal work environment."
            ],
            'problem_solving': [
                "How would you design a system to handle 1 million concurrent users?",
                "If you could improve one thing about our product, what would it be?",
                "Walk me through your approach to learning a new technology.",
                "How do you handle conflicting priorities from different stakeholders?",
                "Describe how you would optimize a slow-performing database query."
            ],
            'cultural_fit': [
                "What motivates you to do your best work?",
                "How do you handle feedback and criticism?",
                "What are your long-term career goals?",
                "Why are you interested in this position?",
                "How do you stay updated with industry trends?"
            ]
        }
        
        self.current_session = []
        self.question_index = 0
        
    def generate_interview_set(self, role_type='general', num_questions=10):
        """Generate a set of interview questions"""
        question_set = []
        
        # Distribution: 40% technical, 30% behavioral, 20% problem-solving, 10% cultural
        technical_count = int(num_questions * 0.4)
        behavioral_count = int(num_questions * 0.3)
        problem_count = int(num_questions * 0.2)
        cultural_count = num_questions - technical_count - behavioral_count - problem_count
        
        question_set.extend(random.sample(self.questions['technical'], min(technical_count, len(self.questions['technical']))))
        question_set.extend(random.sample(self.questions['behavioral'], min(behavioral_count, len(self.questions['behavioral']))))
        question_set.extend(random.sample(self.questions['problem_solving'], min(problem_count, len(self.questions['problem_solving']))))
        question_set.extend(random.sample(self.questions['cultural_fit'], min(cultural_count, len(self.questions['cultural_fit']))))
        
        # Shuffle the questions
        random.shuffle(question_set)
        
        self.current_session = [
            {
                'id': idx,
                'question': q,
                'asked_at': None,
                'answer_duration': 0,
                'transcript': '',
                'score': 0
            }
            for idx, q in enumerate(question_set)
        ]
        
        return self.current_session
    
    def get_next_question(self):
        """Get next question in the interview"""
        if self.question_index < len(self.current_session):
            question = self.current_session[self.question_index]
            question['asked_at'] = datetime.now().isoformat()
            self.question_index += 1
            return question
        return None
    
    def update_answer(self, question_id, transcript, duration, score):
        """Update answer details for a question"""
        if question_id < len(self.current_session):
            self.current_session[question_id]['transcript'] = transcript
            self.current_session[question_id]['answer_duration'] = duration
            self.current_session[question_id]['score'] = score
    
    def get_session_summary(self):
        """Get summary of interview session"""
        return {
            'total_questions': len(self.current_session),
            'questions_answered': self.question_index,
            'average_answer_duration': sum(q['answer_duration'] for q in self.current_session) / max(len(self.current_session), 1),
            'average_score': sum(q['score'] for q in self.current_session) / max(len(self.current_session), 1),
            'questions': self.current_session
        }
    
    def get_questions_by_category(self, category, num_questions):
        """Get questions from a specific category"""
        if category not in self.questions:
            return []
        
        available_questions = self.questions[category]
        # If we need more questions than available, repeat them
        if num_questions > len(available_questions):
            # Repeat the list and take the first num_questions
            repeated = (available_questions * ((num_questions // len(available_questions)) + 1))[:num_questions]
            return repeated
        else:
            # Randomly sample the requested number
            return random.sample(available_questions, num_questions)