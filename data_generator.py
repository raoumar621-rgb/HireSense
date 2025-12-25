import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data(n_samples=500):
    np.random.seed(42)
    
    departments = ['Engineering', 'Sales', 'Marketing', 'Customer Success', 'Product', 'HR', 'Finance']
    roles = {
        'Engineering': ['Software Engineer', 'Senior Engineer', 'DevOps Engineer', 'QA Engineer'],
        'Sales': ['Sales Representative', 'Account Executive', 'Sales Manager'],
        'Marketing': ['Marketing Manager', 'Content Strategist', 'Digital Marketing Specialist'],
        'Customer Success': ['Customer Success Manager', 'Support Specialist'],
        'Product': ['Product Manager', 'Product Designer', 'UX Researcher'],
        'HR': ['HR Specialist', 'Talent Acquisition', 'HR Manager'],
        'Finance': ['Financial Analyst', 'Accountant', 'Controller']
    }
    
    data = []
    base_date = datetime(2024, 1, 1)
    
    for i in range(n_samples):
        department = np.random.choice(departments)
        role = np.random.choice(roles[department])
        
        communication_score = np.random.normal(75, 12)
        technical_score = np.random.normal(70, 15)
        problem_solving_score = np.random.normal(72, 13)
        domain_knowledge_score = np.random.normal(68, 16)
        cultural_fit_score = np.random.normal(73, 11)
        
        communication_score = np.clip(communication_score, 0, 100)
        technical_score = np.clip(technical_score, 0, 100)
        problem_solving_score = np.clip(problem_solving_score, 0, 100)
        domain_knowledge_score = np.clip(domain_knowledge_score, 0, 100)
        cultural_fit_score = np.clip(cultural_fit_score, 0, 100)
        
        response_clarity = np.random.normal(7.5, 1.5)
        response_clarity = np.clip(response_clarity, 0, 10)
        
        sentiment_score = np.random.normal(0.6, 0.2)
        sentiment_score = np.clip(sentiment_score, -1, 1)
        
        interview_duration = np.random.normal(35, 8)
        interview_duration = max(15, min(60, interview_duration))
        
        response_time_avg = np.random.normal(8, 3)
        response_time_avg = max(2, min(20, response_time_avg))
        
        overall_score = (
            communication_score * 0.25 +
            technical_score * 0.25 +
            problem_solving_score * 0.2 +
            domain_knowledge_score * 0.2 +
            cultural_fit_score * 0.1
        )
        
        success_probability = (
            overall_score * 0.4 +
            response_clarity * 5 * 0.2 +
            (sentiment_score + 1) * 50 * 0.15 +
            (interview_duration / 60) * 100 * 0.1 +
            (1 - response_time_avg / 20) * 100 * 0.15
        ) / 100
        
        success_probability = np.clip(success_probability, 0, 1)
        
        noise = np.random.normal(0, 0.15)
        success_probability = np.clip(success_probability + noise, 0, 1)
        
        hired = 1 if success_probability > np.random.uniform(0.4, 0.7) else 0
        
        if hired:
            tenure_months = np.random.exponential(18) if success_probability > 0.6 else np.random.exponential(8)
            tenure_months = min(36, tenure_months)
            successful = 1 if tenure_months > 12 else 0
        else:
            tenure_months = 0
            successful = 0
        
        interview_date = base_date + timedelta(days=i)
        
        data.append({
            'candidate_id': f'CAND_{i+1:04d}',
            'interview_date': interview_date.strftime('%Y-%m-%d'),
            'department': department,
            'role': role,
            'communication_score': round(communication_score, 2),
            'technical_score': round(technical_score, 2),
            'problem_solving_score': round(problem_solving_score, 2),
            'domain_knowledge_score': round(domain_knowledge_score, 2),
            'cultural_fit_score': round(cultural_fit_score, 2),
            'overall_score': round(overall_score, 2),
            'response_clarity': round(response_clarity, 2),
            'sentiment_score': round(sentiment_score, 3),
            'interview_duration_min': round(interview_duration, 1),
            'avg_response_time_sec': round(response_time_avg, 1),
            'hired': hired,
            'tenure_months': round(tenure_months, 1),
            'successful': successful
        })
    
    df = pd.DataFrame(data)
    return df

def get_feature_columns():
    return [
        'communication_score',
        'technical_score',
        'problem_solving_score',
        'domain_knowledge_score',
        'cultural_fit_score',
        'overall_score',
        'response_clarity',
        'sentiment_score',
        'interview_duration_min',
        'avg_response_time_sec'
    ]

def get_feature_descriptions():
    return {
        'communication_score': 'Communication clarity and effectiveness (0-100)',
        'technical_score': 'Technical knowledge and skills (0-100)',
        'problem_solving_score': 'Problem-solving ability (0-100)',
        'domain_knowledge_score': 'Domain-specific expertise (0-100)',
        'cultural_fit_score': 'Cultural alignment (0-100)',
        'overall_score': 'Weighted average of all scores (0-100)',
        'response_clarity': 'Clarity of responses (0-10)',
        'sentiment_score': 'Sentiment analysis (-1 to 1)',
        'interview_duration_min': 'Interview duration in minutes',
        'avg_response_time_sec': 'Average response time in seconds'
    }
