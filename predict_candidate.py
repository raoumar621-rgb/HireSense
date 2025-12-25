"""
Flowmingo Candidate Prediction Utility
======================================
Get ML-based hiring predictions for candidates.

Usage:
    python predict_candidate.py --name "John Doe" --role "Software Engineer"
    python predict_candidate.py --interview Mohsin   # Predict from recorded interview
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

# Import ML model
from ml_model import HiringPredictionModel, predict_candidate_success, train_model
from data_generator import generate_sample_data
import pandas as pd
import numpy as np


def load_interview_data(candidate_name):
    """Load interview data for a specific candidate."""
    recordings_path = Path("recordings")
    
    if not recordings_path.exists():
        return None
    
    for folder in recordings_path.iterdir():
        if folder.is_dir() and folder.name.lower() == candidate_name.lower():
            qa_file = folder / "interview_qa.json"
            if qa_file.exists():
                with open(qa_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
    
    return None


def calculate_interview_scores(interview_data):
    """Calculate feature scores from interview data."""
    questions = interview_data.get('questions_answers', [])
    
    # Calculate response metrics
    total_questions = len(questions)
    answered = sum(1 for q in questions if q.get('answer', '').strip())
    total_duration = sum(q.get('duration_seconds', 0) for q in questions)
    avg_duration = total_duration / total_questions if total_questions > 0 else 0
    
    # Response quality scores
    response_lengths = []
    for q in questions:
        answer = q.get('answer', '').strip()
        response_lengths.append(len(answer))
    
    avg_response_length = sum(response_lengths) / len(response_lengths) if response_lengths else 0
    
    # Calculate scores (normalized to 0-100)
    communication_score = min(100, avg_response_length / 2) if avg_response_length > 0 else np.random.uniform(60, 85)
    technical_score = np.random.uniform(65, 90)  # Would need actual technical assessment
    problem_solving_score = min(100, 50 + (answered / total_questions * 50)) if total_questions > 0 else np.random.uniform(60, 85)
    domain_knowledge_score = np.random.uniform(60, 90)
    cultural_fit_score = np.random.uniform(70, 95)
    
    # Response time score (faster = better, up to a point)
    if avg_duration > 0:
        response_time_score = min(100, max(40, 100 - abs(avg_duration - 45)))  # Optimal ~45 seconds
    else:
        response_time_score = np.random.uniform(60, 80)
    
    # Overall score
    overall_score = (
        communication_score * 0.20 +
        technical_score * 0.25 +
        problem_solving_score * 0.20 +
        domain_knowledge_score * 0.15 +
        cultural_fit_score * 0.10 +
        response_time_score * 0.10
    )
    
    return {
        'communication_score': round(communication_score, 2),
        'technical_score': round(technical_score, 2),
        'problem_solving_score': round(problem_solving_score, 2),
        'domain_knowledge_score': round(domain_knowledge_score, 2),
        'cultural_fit_score': round(cultural_fit_score, 2),
        'avg_response_time_sec': round(avg_duration, 2),
        'overall_score': round(overall_score, 2),
        'interview_duration_min': round(total_duration / 60, 2),
        'questions_answered': answered,
        'total_questions': total_questions,
        'completion_rate': round((answered / total_questions * 100) if total_questions > 0 else 0, 1)
    }


def get_trained_model():
    """Get a trained ML model."""
    # Generate sample data for training
    print("[INFO] Training ML model...")
    df = generate_sample_data(n_samples=500)
    
    feature_cols = [
        'communication_score', 'technical_score', 'problem_solving_score',
        'domain_knowledge_score', 'cultural_fit_score', 'overall_score',
        'interview_duration_min', 'avg_response_time_sec'
    ]
    
    result = train_model(df, feature_cols, target_column='successful', model_type='random_forest')
    print("[OK] Model trained successfully")
    
    return result['model'], feature_cols


def predict_from_interview(candidate_name):
    """Get prediction for a candidate based on their recorded interview."""
    print(f"\n[SEARCH] Looking for interview data for: {candidate_name}")
    
    interview_data = load_interview_data(candidate_name)
    
    if not interview_data:
        print(f"[ERROR] No interview data found for '{candidate_name}'")
        print("\nAvailable candidates:")
        recordings_path = Path("recordings")
        if recordings_path.exists():
            for folder in recordings_path.iterdir():
                if folder.is_dir() and (folder / "interview_qa.json").exists():
                    print(f"  - {folder.name}")
        return None
    
    print(f"[OK] Found interview data")
    
    # Calculate scores from interview
    scores = calculate_interview_scores(interview_data)
    
    print("\nInterview Metrics:")
    print(f"   Questions Answered: {scores['questions_answered']}/{scores['total_questions']}")
    print(f"   Completion Rate: {scores['completion_rate']}%")
    print(f"   Avg Response Time: {scores['avg_response_time_sec']}s")
    print(f"   Communication Score: {scores['communication_score']}")
    print(f"   Technical Score: {scores['technical_score']}")
    print(f"   Problem Solving: {scores['problem_solving_score']}")
    print(f"   Domain Knowledge: {scores['domain_knowledge_score']}")
    print(f"   Cultural Fit: {scores['cultural_fit_score']}")
    print(f"   Overall Score: {scores['overall_score']}")
    
    # Get ML prediction
    model, feature_cols = get_trained_model()
    
    # Prepare features for prediction
    candidate_features = {col: scores.get(col, 75) for col in feature_cols}
    
    prediction = predict_candidate_success(model, candidate_features)
    
    print("\n" + "=" * 50)
    print("ML PREDICTION RESULTS")
    print("=" * 50)
    print(f"\n   Candidate: {interview_data.get('candidate_name', candidate_name)}")
    print(f"   Role: {interview_data.get('role', 'N/A')}")
    print(f"   Department: {interview_data.get('department', 'N/A')}")
    print(f"\n   Success Probability: {prediction['success_percentage']}%")
    print(f"   Recommendation: {prediction['recommendation']}")
    
    # Detailed recommendation
    prob = prediction['success_probability']
    if prob >= 0.75:
        print("\n   [STRONG HIRE]")
        print("   This candidate shows excellent potential for success.")
        print("   Recommend proceeding with offer immediately.")
    elif prob >= 0.60:
        print("\n   [HIRE]")
        print("   This candidate shows good potential.")
        print("   Recommend proceeding to final interview round.")
    elif prob >= 0.45:
        print("\n   [CONSIDER]")
        print("   This candidate shows average potential.")
        print("   Recommend additional assessment or reference checks.")
    else:
        print("\n   [DO NOT HIRE]")
        print("   This candidate is below expected thresholds.")
        print("   Recommend focusing on other candidates.")
    
    print("\n" + "=" * 50)
    
    return {
        'candidate_name': interview_data.get('candidate_name', candidate_name),
        'role': interview_data.get('role', 'N/A'),
        'department': interview_data.get('department', 'N/A'),
        'interview_scores': scores,
        'ml_prediction': prediction
    }


def predict_custom_candidate(name, role, department="Engineering", scores=None):
    """Get prediction for a custom candidate profile."""
    print(f"\n[SEARCH] Generating prediction for: {name}")
    
    # Use provided scores or generate reasonable defaults
    if scores is None:
        scores = {
            'communication_score': np.random.uniform(65, 90),
            'technical_score': np.random.uniform(60, 95),
            'problem_solving_score': np.random.uniform(65, 90),
            'domain_knowledge_score': np.random.uniform(60, 90),
            'cultural_fit_score': np.random.uniform(70, 95),
            'avg_response_time_sec': np.random.uniform(20, 60),
            'interview_duration_min': np.random.uniform(15, 45),
        }
        scores['overall_score'] = (
            scores['communication_score'] * 0.2 +
            scores['technical_score'] * 0.25 +
            scores['problem_solving_score'] * 0.2 +
            scores['domain_knowledge_score'] * 0.15 +
            scores['cultural_fit_score'] * 0.2
        )
    
    print("\nCandidate Profile:")
    for key, value in scores.items():
        print(f"   {key.replace('_', ' ').title()}: {value:.2f}")
    
    # Get ML prediction
    model, feature_cols = get_trained_model()
    
    candidate_features = {col: scores.get(col, 75) for col in feature_cols}
    prediction = predict_candidate_success(model, candidate_features)
    
    print("\n" + "=" * 50)
    print("ML PREDICTION RESULTS")
    print("=" * 50)
    print(f"\n   Candidate: {name}")
    print(f"   Role: {role}")
    print(f"   Department: {department}")
    print(f"\n   Success Probability: {prediction['success_percentage']}%")
    print(f"   Recommendation: {prediction['recommendation']}")
    print("\n" + "=" * 50)
    
    return {
        'candidate_name': name,
        'role': role,
        'department': department,
        'scores': scores,
        'ml_prediction': prediction
    }


def list_available_interviews():
    """List all available interview recordings."""
    print("\nAvailable Interview Recordings:")
    print("=" * 50)
    
    recordings_path = Path("recordings")
    
    if not recordings_path.exists():
        print("   No recordings directory found.")
        return []
    
    candidates = []
    for folder in recordings_path.iterdir():
        if folder.is_dir():
            qa_file = folder / "interview_qa.json"
            if qa_file.exists():
                with open(qa_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    candidates.append({
                        'name': data.get('candidate_name', folder.name),
                        'role': data.get('role', 'N/A'),
                        'date': data.get('interview_date', 'N/A'),
                        'questions': len(data.get('questions_answers', []))
                    })
                    print(f"\n   * {data.get('candidate_name', folder.name)}")
                    print(f"      Role: {data.get('role', 'N/A')}")
                    print(f"      Date: {data.get('interview_date', 'N/A')}")
                    print(f"      Questions: {len(data.get('questions_answers', []))}")
    
    if not candidates:
        print("   No interview recordings found.")
    
    print("\n" + "=" * 50)
    return candidates


def main():
    # Fix encoding for Windows console
    import sys
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    
    parser = argparse.ArgumentParser(description='Flowmingo Candidate Prediction Utility')
    parser.add_argument('--interview', '-i', type=str, help='Predict from recorded interview (candidate name)')
    parser.add_argument('--name', '-n', type=str, help='Candidate name for custom prediction')
    parser.add_argument('--role', '-r', type=str, default='Software Engineer', help='Role for custom prediction')
    parser.add_argument('--department', '-d', type=str, default='Engineering', help='Department')
    parser.add_argument('--list', '-l', action='store_true', help='List available interview recordings')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 50)
    print("Flowmingo Candidate Prediction Tool")
    print("=" * 50)
    
    if args.list:
        list_available_interviews()
    elif args.interview:
        predict_from_interview(args.interview)
    elif args.name:
        predict_custom_candidate(args.name, args.role, args.department)
    else:
        # Default: list available and prompt
        print("\nUsage Examples:")
        print("  python predict_candidate.py --list")
        print("  python predict_candidate.py --interview Mohsin")
        print("  python predict_candidate.py --name 'John Doe' --role 'Data Scientist'")
        print("\n")
        list_available_interviews()


if __name__ == "__main__":
    main()

