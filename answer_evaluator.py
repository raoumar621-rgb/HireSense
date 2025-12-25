"""
Flowmingo Answer Evaluator
==========================
Real content-based scoring of interview answers against questions.
Evaluates relevance, key concepts, completeness, and quality.
"""

import re
from typing import Dict, List, Tuple


class AnswerEvaluator:
    """Evaluate interview answers based on question relevance and content quality."""
    
    def __init__(self):
        # Non-substantive phrases that indicate "I don't know" or avoidance
        # Includes English, Hindi, Hinglish, and common variations
        self.non_substantive_phrases = [
            # English
            "i don't know", "i dont know", "i do not know", "not sure", 
            "i'm not sure", "im not sure", "no idea", "i have no idea",
            "i haven't", "i havent", "i have not", "haven't done",
            "never done", "no experience", "don't have experience",
            "still learning", "just learning", "i am learning",
            "can't answer", "cannot answer", "don't understand",
            "not familiar", "not worked", "haven't worked",
            "i guess", "maybe", "perhaps", "probably not",
            "skip this", "pass", "next question",
            
            # Hindi/Hinglish common phrases
            "nahi pata", "nahin pata", "pata nahi", "mujhe nahi pata",
            "nahin kiya", "nahi kiya", "kiya nahin", "kiya nahi",
            "nahin kar", "nahi kar", "kar nahin", "kar nahi",
            "kam nahin", "kaam nahi", "kaam nahin",
            "learning", "seekh raha", "seekh rahi", "sikh raha",
            "abhi learning", "abhi seekh", "still learning",
            "koi experience nahi", "experience nahi hai",
            "koi baat nahin", "koi baat nahi",
            "maine to koi", "maine koi", 
            "aisa kuch nahi", "aisa kuch nahin",
            "kuch nahi", "kuch nahin",
            "samajh nahi", "samajh nahin",
            "idea nahi", "idea nahin",
            
            # Urdu variations
            "mujhe maloom nahi", "maloom nahi",
            "koi tajurba nahi", "tajurba nahi"
        ]
        
        # Irrelevant/wrong understanding indicators
        self.irrelevant_indicators = [
            # Cloud computing confusion with weather
            "badal", "badalon", "weather", "rain", "sky",
            "chand", "moon", "ghar banana", "house",
            
            # Generic off-topic
            "movie", "film", "cricket", "football", "game",
            "food", "khana", "restaurant",
            
            # Jokes or non-serious
            "haha", "lol", "joke", "mazak", "funny"
        ]
        
        # Define expected concepts/keywords for common technical questions
        self.question_criteria = {
            # Machine Learning / AI Questions
            "supervised.*unsupervised": {
                "keywords": ["labeled", "unlabeled", "training data", "classification", "regression", 
                            "clustering", "labels", "target", "prediction", "algorithm", "model",
                            "examples", "features", "output", "input"],
                "key_concepts": [
                    ("supervised", ["labeled data", "classification", "regression", "target variable", "prediction"]),
                    ("unsupervised", ["clustering", "unlabeled", "patterns", "grouping", "dimensionality"])
                ],
                "min_concepts": 3,
                "ideal_length": 100
            },
            
            # Cloud Platforms
            "cloud.*aws|azure|gcp|cloud platform": {
                "keywords": ["aws", "azure", "gcp", "google cloud", "ec2", "s3", "lambda", 
                            "kubernetes", "docker", "serverless", "compute", "storage",
                            "deploy", "scale", "infrastructure", "devops", "ci/cd"],
                "key_concepts": [
                    ("experience", ["years", "projects", "production", "deployed", "managed"]),
                    ("services", ["ec2", "s3", "lambda", "rds", "azure", "gcp", "kubernetes"])
                ],
                "min_concepts": 2,
                "ideal_length": 80
            },
            
            # Debugging
            "debug.*production|production.*issue|troubleshoot": {
                "keywords": ["logs", "monitoring", "metrics", "reproduce", "isolate", "root cause",
                            "stack trace", "error", "investigation", "testing", "rollback",
                            "analyze", "diagnose", "fix", "patch", "hotfix"],
                "key_concepts": [
                    ("approach", ["systematic", "step by step", "isolate", "reproduce", "analyze"]),
                    ("tools", ["logs", "monitoring", "debugger", "profiler", "tracing"])
                ],
                "min_concepts": 2,
                "ideal_length": 100
            },
            
            # Data Structures
            "data structure|array|linked list|tree|hash": {
                "keywords": ["array", "list", "tree", "hash", "stack", "queue", "graph",
                            "time complexity", "space complexity", "o(n)", "o(1)", "big o",
                            "insert", "delete", "search", "traverse"],
                "key_concepts": [
                    ("structures", ["array", "list", "tree", "hash", "graph", "stack", "queue"]),
                    ("complexity", ["time", "space", "o(n)", "o(1)", "efficiency"])
                ],
                "min_concepts": 2,
                "ideal_length": 80
            },
            
            # API Design
            "api|rest|restful|endpoint": {
                "keywords": ["rest", "restful", "http", "get", "post", "put", "delete",
                            "endpoint", "json", "authentication", "authorization", "status code",
                            "versioning", "documentation", "swagger"],
                "key_concepts": [
                    ("principles", ["rest", "stateless", "resource", "http methods"]),
                    ("practices", ["versioning", "authentication", "documentation", "error handling"])
                ],
                "min_concepts": 2,
                "ideal_length": 80
            },
            
            # Database
            "database|sql|nosql|query": {
                "keywords": ["sql", "nosql", "query", "join", "index", "normalization",
                            "transaction", "acid", "mongodb", "postgresql", "mysql",
                            "schema", "table", "relationship"],
                "key_concepts": [
                    ("sql", ["query", "join", "index", "transaction", "normalization"]),
                    ("nosql", ["mongodb", "document", "scalability", "flexibility"])
                ],
                "min_concepts": 2,
                "ideal_length": 80
            },
            
            # Behavioral - Teamwork
            "team|collaborate|conflict|disagree": {
                "keywords": ["team", "collaborate", "communication", "conflict", "resolution",
                            "compromise", "listen", "feedback", "support", "together",
                            "shared", "goal", "outcome"],
                "key_concepts": [
                    ("situation", ["project", "team", "challenge", "problem"]),
                    ("action", ["discussed", "proposed", "resolved", "compromised"]),
                    ("result", ["outcome", "learned", "improved", "successful"])
                ],
                "min_concepts": 2,
                "ideal_length": 100
            },
            
            # Behavioral - Challenge/Problem
            "challenge|difficult|problem.*solve|overcome": {
                "keywords": ["challenge", "problem", "solution", "approach", "overcome",
                            "learned", "result", "success", "failure", "improve",
                            "strategy", "analyze", "implement"],
                "key_concepts": [
                    ("situation", ["faced", "encountered", "challenge", "problem"]),
                    ("action", ["analyzed", "approached", "implemented", "solved"]),
                    ("result", ["outcome", "learned", "achieved", "improved"])
                ],
                "min_concepts": 2,
                "ideal_length": 100
            },
            
            # Leadership
            "lead|leadership|manage|mentor": {
                "keywords": ["lead", "leadership", "manage", "mentor", "guide", "delegate",
                            "motivate", "inspire", "decision", "responsibility", "team",
                            "project", "goal", "vision"],
                "key_concepts": [
                    ("experience", ["led", "managed", "mentored", "guided"]),
                    ("skills", ["communication", "delegation", "motivation", "decision"])
                ],
                "min_concepts": 2,
                "ideal_length": 100
            },
            
            # System Design
            "system.*design|architect|scalab": {
                "keywords": ["scalability", "availability", "reliability", "microservices",
                            "load balancer", "cache", "database", "api", "queue",
                            "distributed", "latency", "throughput"],
                "key_concepts": [
                    ("components", ["load balancer", "cache", "database", "queue", "api"]),
                    ("principles", ["scalability", "availability", "reliability", "performance"])
                ],
                "min_concepts": 2,
                "ideal_length": 120
            }
        }
        
        # Default criteria for unknown questions
        self.default_criteria = {
            "keywords": [],
            "key_concepts": [],
            "min_concepts": 1,
            "ideal_length": 50
        }
    
    def get_question_criteria(self, question: str) -> Dict:
        """Get evaluation criteria for a specific question."""
        question_lower = question.lower()
        
        for pattern, criteria in self.question_criteria.items():
            if re.search(pattern, question_lower):
                return criteria
        
        return self.default_criteria
    
    def count_keywords(self, answer: str, keywords: List[str]) -> Tuple[int, List[str]]:
        """Count how many relevant keywords are in the answer."""
        answer_lower = answer.lower()
        found_keywords = []
        
        for keyword in keywords:
            if keyword.lower() in answer_lower:
                found_keywords.append(keyword)
        
        return len(found_keywords), found_keywords
    
    def check_concepts(self, answer: str, key_concepts: List[Tuple]) -> Tuple[int, List[str]]:
        """Check if key concepts are addressed in the answer."""
        answer_lower = answer.lower()
        found_concepts = []
        
        for concept_name, concept_keywords in key_concepts:
            for keyword in concept_keywords:
                if keyword.lower() in answer_lower:
                    found_concepts.append(concept_name)
                    break
        
        return len(set(found_concepts)), list(set(found_concepts))
    
    def check_non_substantive(self, answer: str) -> Tuple[bool, str]:
        """Check if answer is a non-substantive 'I don't know' type response."""
        answer_lower = answer.lower()
        
        for phrase in self.non_substantive_phrases:
            if phrase in answer_lower:
                return True, f"Non-substantive response detected: '{phrase}'"
        
        return False, ""
    
    def check_irrelevant_content(self, question: str, answer: str) -> Tuple[bool, str]:
        """Check if answer contains irrelevant or wrong-understanding content."""
        answer_lower = answer.lower()
        question_lower = question.lower()
        
        # Check for cloud computing confusion with weather
        if 'cloud' in question_lower:
            weather_words = ['badal', 'badalon', 'weather', 'rain', 'sky', 'chand', 'moon', 'ghar banana']
            for word in weather_words:
                if word in answer_lower:
                    return True, "Confused cloud computing with weather/unrelated topic"
        
        # Check for general irrelevant indicators
        for indicator in self.irrelevant_indicators:
            if indicator in answer_lower:
                # Make sure it's not a valid technical context
                if indicator == 'cloud' and 'aws' in answer_lower:
                    continue  # This is valid
                return True, f"Irrelevant content detected: '{indicator}'"
        
        return False, ""
    
    def evaluate_answer(self, question: str, answer: str) -> Dict:
        """
        Evaluate an answer based on the question.
        
        Returns:
            Dict with scores and detailed breakdown
        """
        # Handle empty or missing answers
        if not answer or not answer.strip():
            return {
                'total_score': 0,
                'relevance_score': 0,
                'completeness_score': 0,
                'quality_score': 0,
                'keyword_score': 0,
                'found_keywords': [],
                'found_concepts': [],
                'feedback': "No answer provided",
                'recommendation': "Candidate did not respond to this question."
            }
        
        answer = answer.strip()
        
        # CHECK 1: Is this a non-substantive "I don't know" type answer?
        is_non_substantive, non_sub_reason = self.check_non_substantive(answer)
        if is_non_substantive:
            return {
                'total_score': 5,
                'relevance_score': 0,
                'completeness_score': 5,
                'quality_score': 0,
                'keyword_score': 0,
                'found_keywords': [],
                'found_concepts': [],
                'feedback': f"Non-substantive answer. {non_sub_reason}. Candidate admitted lack of knowledge/experience.",
                'recommendation': "[POOR] Candidate could not answer this question."
            }
        
        # CHECK 2: Is the answer irrelevant or showing wrong understanding?
        is_irrelevant, irrelevant_reason = self.check_irrelevant_content(question, answer)
        if is_irrelevant:
            return {
                'total_score': 10,
                'relevance_score': 0,
                'completeness_score': 5,
                'quality_score': 5,
                'keyword_score': 0,
                'found_keywords': [],
                'found_concepts': [],
                'feedback': f"Irrelevant answer. {irrelevant_reason}. Answer does not address the technical question.",
                'recommendation': "[POOR] Answer shows misunderstanding of the topic."
            }
        
        criteria = self.get_question_criteria(question)
        
        # 1. Keyword Analysis (0-30 points)
        keyword_count, found_keywords = self.count_keywords(answer, criteria['keywords'])
        max_keywords = min(len(criteria['keywords']), 8)  # Cap at 8 for scoring
        keyword_score = min(30, (keyword_count / max(max_keywords, 1)) * 30) if criteria['keywords'] else 15
        
        # 2. Concept Coverage (0-30 points)
        concept_count, found_concepts = self.check_concepts(answer, criteria['key_concepts'])
        min_concepts = criteria['min_concepts']
        concept_score = min(30, (concept_count / max(min_concepts, 1)) * 30) if criteria['key_concepts'] else 15
        
        # 3. Answer Length/Completeness (0-20 points)
        ideal_length = criteria['ideal_length']
        answer_length = len(answer)
        
        if answer_length >= ideal_length:
            length_score = 20
        elif answer_length >= ideal_length * 0.5:
            length_score = 15
        elif answer_length >= ideal_length * 0.25:
            length_score = 10
        else:
            length_score = 5
        
        # 4. Quality Indicators (0-20 points)
        quality_score = 10  # Base score
        
        # Check for specific examples
        if any(word in answer.lower() for word in ['for example', 'such as', 'instance', 'specifically']):
            quality_score += 3
        
        # Check for structured response
        if any(word in answer.lower() for word in ['first', 'second', 'then', 'finally', 'next']):
            quality_score += 3
        
        # Check for personal experience
        if any(word in answer.lower() for word in ['i have', 'i worked', 'my experience', 'in my']):
            quality_score += 2
        
        # Penalize very short or generic answers
        if answer_length < 20:
            quality_score = max(0, quality_score - 5)
        
        # Check for filler/non-substantive answers
        filler_phrases = ['i dont know', 'not sure', 'maybe', 'i guess', 'answer it']
        if any(phrase in answer.lower() for phrase in filler_phrases):
            quality_score = max(0, quality_score - 10)
        
        # CRITICAL: If NO keywords found and NO concepts covered, heavily penalize
        # This catches answers that are long but completely irrelevant
        if keyword_count == 0 and concept_count == 0:
            quality_score = max(0, quality_score - 8)
            # Also reduce the base scores since answer has no relevance
            keyword_score = 0
            concept_score = 0
        
        # Check for non-English answers without technical terms
        # If answer is long but has 0 keywords, it's likely off-topic
        if answer_length > 50 and keyword_count == 0 and criteria['keywords']:
            quality_score = max(0, quality_score - 5)
        
        quality_score = min(20, quality_score)
        
        # Calculate total score
        total_score = keyword_score + concept_score + length_score + quality_score
        
        # Generate feedback
        feedback = self._generate_feedback(
            total_score, keyword_count, concept_count, answer_length, 
            found_keywords, found_concepts, criteria
        )
        
        # Generate recommendation
        recommendation = self._get_recommendation(total_score)
        
        return {
            'total_score': round(total_score, 1),
            'relevance_score': round(keyword_score + concept_score, 1),
            'completeness_score': round(length_score, 1),
            'quality_score': round(quality_score, 1),
            'keyword_score': round(keyword_score, 1),
            'concept_score': round(concept_score, 1),
            'found_keywords': found_keywords[:5],  # Top 5
            'found_concepts': found_concepts,
            'answer_length': answer_length,
            'feedback': feedback,
            'recommendation': recommendation
        }
    
    def _generate_feedback(self, score, keyword_count, concept_count, length, 
                          found_keywords, found_concepts, criteria) -> str:
        """Generate detailed feedback based on evaluation."""
        feedback_parts = []
        
        if score >= 80:
            feedback_parts.append("Excellent answer demonstrating strong knowledge.")
        elif score >= 60:
            feedback_parts.append("Good answer with relevant content.")
        elif score >= 40:
            feedback_parts.append("Adequate answer but missing some key points.")
        elif score >= 20:
            feedback_parts.append("Weak answer lacking depth and relevance.")
        else:
            feedback_parts.append("Poor or non-substantive answer.")
        
        if found_keywords:
            feedback_parts.append(f"Mentioned relevant terms: {', '.join(found_keywords[:3])}")
        elif criteria['keywords']:
            feedback_parts.append("Missing key technical terms.")
        
        if found_concepts:
            feedback_parts.append(f"Covered concepts: {', '.join(found_concepts)}")
        elif criteria['key_concepts']:
            feedback_parts.append("Key concepts not addressed.")
        
        if length < 30:
            feedback_parts.append("Answer is too brief.")
        
        return " ".join(feedback_parts)
    
    def _get_recommendation(self, score: float) -> str:
        """Get recommendation based on score."""
        if score >= 80:
            return "[EXCELLENT] Strong candidate response"
        elif score >= 60:
            return "[GOOD] Satisfactory response"
        elif score >= 40:
            return "[FAIR] Needs improvement"
        elif score >= 20:
            return "[WEAK] Below expectations"
        else:
            return "[POOR] Unsatisfactory response"
    
    def evaluate_interview(self, questions_answers: List[Dict]) -> Dict:
        """
        Evaluate a complete interview session.
        
        Args:
            questions_answers: List of dicts with 'question' and 'answer' keys
        
        Returns:
            Dict with overall evaluation and per-question breakdown
        """
        evaluations = []
        total_score = 0
        
        for qa in questions_answers:
            question = qa.get('question', '')
            answer = qa.get('answer', '')
            
            evaluation = self.evaluate_answer(question, answer)
            evaluation['question'] = question
            evaluation['answer'] = answer
            evaluation['question_number'] = qa.get('question_number', len(evaluations) + 1)
            
            evaluations.append(evaluation)
            total_score += evaluation['total_score']
        
        num_questions = len(evaluations)
        avg_score = total_score / num_questions if num_questions > 0 else 0
        
        # Calculate category scores
        answered_count = sum(1 for e in evaluations if e['total_score'] > 0)
        excellent_count = sum(1 for e in evaluations if e['total_score'] >= 80)
        good_count = sum(1 for e in evaluations if 60 <= e['total_score'] < 80)
        weak_count = sum(1 for e in evaluations if e['total_score'] < 40)
        
        # Overall recommendation
        if avg_score >= 75:
            overall_recommendation = "[STRONG HIRE] Candidate demonstrated excellent knowledge"
        elif avg_score >= 60:
            overall_recommendation = "[HIRE] Candidate showed good competency"
        elif avg_score >= 45:
            overall_recommendation = "[CONSIDER] Mixed performance, needs further evaluation"
        else:
            overall_recommendation = "[DO NOT HIRE] Candidate did not meet expectations"
        
        return {
            'average_score': round(avg_score, 1),
            'total_questions': num_questions,
            'answered_questions': answered_count,
            'excellent_answers': excellent_count,
            'good_answers': good_count,
            'weak_answers': weak_count,
            'overall_recommendation': overall_recommendation,
            'question_evaluations': evaluations
        }


def evaluate_single_answer(question: str, answer: str) -> Dict:
    """Quick function to evaluate a single Q&A pair."""
    evaluator = AnswerEvaluator()
    return evaluator.evaluate_answer(question, answer)


def evaluate_interview_session(questions_answers: List[Dict]) -> Dict:
    """Quick function to evaluate a complete interview."""
    evaluator = AnswerEvaluator()
    return evaluator.evaluate_interview(questions_answers)


# Example usage
if __name__ == "__main__":
    import sys
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    
    evaluator = AnswerEvaluator()
    
    # Test examples
    test_cases = [
        {
            "question": "Explain the difference between supervised and unsupervised learning.",
            "answer": "Supervised learning uses labeled training data where we know the target output, like classification and regression. Unsupervised learning finds patterns in unlabeled data through clustering and dimensionality reduction."
        },
        {
            "question": "Explain the difference between supervised and unsupervised learning.",
            "answer": "answer it answer it"
        },
        {
            "question": "How do you approach debugging a complex production issue?",
            "answer": "I follow a systematic approach: first, I check the logs and monitoring metrics to understand the scope. Then I try to reproduce the issue in a test environment. I isolate the problem by analyzing stack traces and use debugging tools to find the root cause. Finally, I implement a fix and add tests to prevent recurrence."
        },
        {
            "question": "What is your experience with cloud platforms like AWS or Azure?",
            "answer": ""
        }
    ]
    
    print("=" * 60)
    print("ANSWER EVALUATOR TEST")
    print("=" * 60)
    
    for i, tc in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Q: {tc['question'][:60]}...")
        print(f"A: {tc['answer'][:60] if tc['answer'] else '(No answer)'}...")
        
        result = evaluator.evaluate_answer(tc['question'], tc['answer'])
        
        print(f"\nScore: {result['total_score']}/100")
        print(f"  - Relevance: {result['relevance_score']}/60")
        print(f"  - Completeness: {result['completeness_score']}/20")
        print(f"  - Quality: {result['quality_score']}/20")
        print(f"Keywords Found: {result['found_keywords']}")
        print(f"Concepts Covered: {result['found_concepts']}")
        print(f"Feedback: {result['feedback']}")
        print(f"Recommendation: {result['recommendation']}")
    
    print("\n" + "=" * 60)

