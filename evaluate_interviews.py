"""
Flowmingo Interview Evaluation Report Generator
================================================
This script generates detailed evaluation reports from recorded interviews.

Usage:
    python evaluate_interviews.py                    # Evaluate all interviews
    python evaluate_interviews.py --candidate Mohsin # Evaluate specific candidate
    python evaluate_interviews.py --output report.html # Save as HTML
"""

import os
import json
import argparse
from datetime import datetime
from pathlib import Path

# Optional: For ML predictions
try:
    from ml_model import HiringPredictionModel, predict_candidate_success
    from data_generator import generate_sample_data
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Import answer evaluator for content-based scoring
try:
    from answer_evaluator import AnswerEvaluator
    EVALUATOR_AVAILABLE = True
except ImportError:
    EVALUATOR_AVAILABLE = False


class InterviewEvaluator:
    """Evaluate recorded interview sessions and generate reports."""
    
    def __init__(self, recordings_dir="recordings"):
        self.recordings_dir = Path(recordings_dir)
        self.interviews = []
        self.load_all_interviews()
    
    def load_all_interviews(self):
        """Load all interview data from recordings directory."""
        if not self.recordings_dir.exists():
            print(f"[ERROR] Recordings directory not found: {self.recordings_dir}")
            return
        
        for candidate_folder in self.recordings_dir.iterdir():
            if candidate_folder.is_dir():
                qa_file = candidate_folder / "interview_qa.json"
                if qa_file.exists():
                    with open(qa_file, 'r', encoding='utf-8') as f:
                        interview_data = json.load(f)
                        interview_data['folder_path'] = str(candidate_folder)
                        interview_data['video_files'] = self._get_video_files(candidate_folder)
                        self.interviews.append(interview_data)
        
        print(f"[OK] Loaded {len(self.interviews)} interview(s)")
    
    def _get_video_files(self, folder):
        """Get list of video files in a candidate folder."""
        video_extensions = ['.webm', '.mp4', '.avi', '.mov']
        videos = []
        for file in folder.iterdir():
            if file.suffix.lower() in video_extensions:
                videos.append({
                    'filename': file.name,
                    'path': str(file),
                    'size_mb': round(file.stat().st_size / (1024 * 1024), 2)
                })
        return videos
    
    def evaluate_interview(self, interview_data):
        """Generate evaluation metrics for a single interview using content-based scoring."""
        questions = interview_data.get('questions_answers', [])
        
        # Calculate basic metrics
        total_questions = len(questions)
        answered_questions = sum(1 for q in questions if q.get('answer', '').strip())
        total_duration = sum(q.get('duration_seconds', 0) for q in questions)
        avg_duration = total_duration / total_questions if total_questions > 0 else 0
        
        # Use content-based answer evaluation if available
        response_scores = []
        question_evaluations = []
        
        if EVALUATOR_AVAILABLE:
            evaluator = AnswerEvaluator()
            for q in questions:
                question_text = q.get('question', '')
                answer_text = q.get('answer', '').strip()
                
                # Get real content-based evaluation
                eval_result = evaluator.evaluate_answer(question_text, answer_text)
                response_scores.append(eval_result['total_score'])
                question_evaluations.append({
                    'question_number': q.get('question_number', len(question_evaluations) + 1),
                    'question': question_text,
                    'answer': answer_text,
                    'score': eval_result['total_score'],
                    'relevance_score': eval_result['relevance_score'],
                    'completeness_score': eval_result['completeness_score'],
                    'quality_score': eval_result['quality_score'],
                    'found_keywords': eval_result['found_keywords'],
                    'found_concepts': eval_result['found_concepts'],
                    'feedback': eval_result['feedback'],
                    'recommendation': eval_result['recommendation']
                })
        else:
            # Fallback to length-based scoring
            for q in questions:
                answer = q.get('answer', '').strip()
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
                response_scores.append(score)
                question_evaluations.append({
                    'question_number': q.get('question_number', len(question_evaluations) + 1),
                    'question': q.get('question', ''),
                    'answer': answer,
                    'score': score,
                    'feedback': 'Length-based scoring (basic mode)',
                    'recommendation': ''
                })
        
        avg_response_score = sum(response_scores) / len(response_scores) if response_scores else 0
        
        # Completion rate
        completion_rate = (answered_questions / total_questions * 100) if total_questions > 0 else 0
        
        # Count answer quality tiers
        excellent_count = sum(1 for s in response_scores if s >= 80)
        good_count = sum(1 for s in response_scores if 60 <= s < 80)
        fair_count = sum(1 for s in response_scores if 40 <= s < 60)
        weak_count = sum(1 for s in response_scores if s < 40)
        
        # Overall score calculation (weighted)
        overall_score = (
            avg_response_score * 0.7 +  # Content quality weight (primary factor)
            completion_rate * 0.2 +      # Completion weight
            min(100, (60 / max(avg_duration, 1)) * 50) * 0.1  # Time efficiency weight
        )
        
        return {
            'total_questions': total_questions,
            'answered_questions': answered_questions,
            'completion_rate': round(completion_rate, 1),
            'total_duration_seconds': round(total_duration, 1),
            'avg_duration_seconds': round(avg_duration, 1),
            'avg_response_score': round(avg_response_score, 1),
            'overall_score': round(overall_score, 1),
            'recommendation': self._get_recommendation(overall_score),
            'response_scores': response_scores,
            'question_evaluations': question_evaluations,
            'excellent_answers': excellent_count,
            'good_answers': good_count,
            'fair_answers': fair_count,
            'weak_answers': weak_count,
            'scoring_method': 'Content-Based' if EVALUATOR_AVAILABLE else 'Length-Based'
        }
    
    def _get_recommendation(self, score):
        """Get hiring recommendation based on score."""
        if score >= 75:
            return "[STRONG HIRE] - Excellent performance"
        elif score >= 60:
            return "[HIRE] - Good performance"
        elif score >= 45:
            return "[CONSIDER] - Average performance, needs review"
        else:
            return "[DO NOT HIRE] - Below expectations"
    
    def generate_report(self, candidate_name=None):
        """Generate evaluation report for all or specific candidate."""
        if candidate_name:
            interviews = [i for i in self.interviews 
                         if i.get('candidate_name', '').lower() == candidate_name.lower()]
        else:
            interviews = self.interviews
        
        if not interviews:
            print(f"[ERROR] No interviews found" + (f" for '{candidate_name}'" if candidate_name else ""))
            return None
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_interviews': len(interviews),
            'evaluations': []
        }
        
        for interview in interviews:
            evaluation = self.evaluate_interview(interview)
            report['evaluations'].append({
                'candidate_info': {
                    'name': interview.get('candidate_name', 'Unknown'),
                    'id': interview.get('candidate_id', 'N/A'),
                    'role': interview.get('role', 'N/A'),
                    'department': interview.get('department', 'N/A'),
                    'interview_type': interview.get('interview_type', 'N/A'),
                    'interview_date': interview.get('interview_date', 'N/A'),
                },
                'metrics': evaluation,
                'questions': interview.get('questions_answers', []),
                'video_files': interview.get('video_files', []),
                'folder_path': interview.get('folder_path', '')
            })
        
        return report
    
    def print_report(self, report):
        """Print formatted report to console with content-based evaluation."""
        if not report:
            return
        
        print("\n" + "=" * 60)
        print("FLOWMINGO INTERVIEW EVALUATION REPORT")
        print("(Content-Based Answer Scoring)")
        print("=" * 60)
        print(f"Generated: {report['generated_at']}")
        print(f"Total Interviews: {report['total_interviews']}")
        print("=" * 60)
        
        for eval_data in report['evaluations']:
            info = eval_data['candidate_info']
            metrics = eval_data['metrics']
            
            print(f"\n{'=' * 60}")
            print(f"CANDIDATE: {info['name']}")
            print(f"{'=' * 60}")
            print(f"   ID: {info['id']}")
            print(f"   Role: {info['role']}")
            print(f"   Department: {info['department']}")
            print(f"   Interview Type: {info['interview_type']}")
            print(f"   Date: {info['interview_date']}")
            
            print(f"\nOVERALL METRICS:")
            print(f"   Scoring Method: {metrics.get('scoring_method', 'Content-Based')}")
            print(f"   Questions Answered: {metrics['answered_questions']}/{metrics['total_questions']}")
            print(f"   Completion Rate: {metrics['completion_rate']}%")
            print(f"   Total Duration: {metrics['total_duration_seconds']}s")
            print(f"   Avg Response Time: {metrics['avg_duration_seconds']}s")
            print(f"   Avg Content Score: {metrics['avg_response_score']}/100")
            print(f"   OVERALL SCORE: {metrics['overall_score']}/100")
            
            # Show answer quality breakdown
            if 'excellent_answers' in metrics:
                print(f"\nANSWER QUALITY BREAKDOWN:")
                print(f"   Excellent (80+): {metrics.get('excellent_answers', 0)}")
                print(f"   Good (60-79): {metrics.get('good_answers', 0)}")
                print(f"   Fair (40-59): {metrics.get('fair_answers', 0)}")
                print(f"   Weak (<40): {metrics.get('weak_answers', 0)}")
            
            print(f"\nRECOMMENDATION:")
            print(f"   {metrics['recommendation']}")
            
            print(f"\nDETAILED QUESTION ANALYSIS:")
            print("-" * 60)
            
            # Use detailed question evaluations if available
            question_evals = metrics.get('question_evaluations', [])
            if question_evals:
                for qe in question_evals:
                    print(f"\n   Q{qe['question_number']}: {qe['question'][:55]}...")
                    answer = qe.get('answer', '') or "(No response)"
                    print(f"   Answer: {answer[:70]}{'...' if len(answer) > 70 else ''}")
                    print(f"   SCORE: {qe['score']}/100")
                    
                    # Show score breakdown
                    if 'relevance_score' in qe:
                        print(f"      - Relevance: {qe['relevance_score']}/60")
                        print(f"      - Completeness: {qe['completeness_score']}/20")
                        print(f"      - Quality: {qe['quality_score']}/20")
                    
                    # Show keywords and concepts found
                    if qe.get('found_keywords'):
                        print(f"   Keywords: {', '.join(qe['found_keywords'][:4])}")
                    if qe.get('found_concepts'):
                        print(f"   Concepts: {', '.join(qe['found_concepts'])}")
                    
                    # Show feedback
                    if qe.get('feedback'):
                        print(f"   Feedback: {qe['feedback'][:70]}...")
                    if qe.get('recommendation'):
                        print(f"   Status: {qe['recommendation']}")
            else:
                # Fallback to old format
                for i, q in enumerate(eval_data['questions']):
                    answer = q.get('answer', '').strip() or "(No response)"
                    score = metrics['response_scores'][i] if i < len(metrics['response_scores']) else 0
                    print(f"\n   Q{q['question_number']}: {q['question'][:60]}...")
                    print(f"   Answer: {answer[:80]}{'...' if len(answer) > 80 else ''}")
                    print(f"   Duration: {q.get('duration_seconds', 0):.1f}s | Score: {score}/100")
            
            if eval_data['video_files']:
                print(f"\nVIDEO RECORDINGS:")
                for video in eval_data['video_files']:
                    print(f"   - {video['filename']} ({video['size_mb']} MB)")
        
        print("\n" + "=" * 60)
        print("END OF REPORT")
        print("=" * 60 + "\n")
    
    def save_html_report(self, report, output_path="interview_report.html"):
        """Save report as HTML file."""
        if not report:
            return
        
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Flowmingo Interview Evaluation Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #e4e4e4;
            min-height: 100vh;
            padding: 2rem;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ 
            text-align: center; 
            padding: 2rem;
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            margin-bottom: 2rem;
        }}
        .header h1 {{ 
            color: #667eea; 
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }}
        .header .meta {{ color: #888; font-size: 0.9rem; }}
        .candidate-card {{
            background: rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 2rem;
            margin-bottom: 2rem;
            border-left: 4px solid #667eea;
        }}
        .candidate-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        .candidate-name {{ font-size: 1.8rem; color: #fff; }}
        .score-badge {{
            padding: 0.75rem 1.5rem;
            border-radius: 25px;
            font-weight: bold;
            font-size: 1.1rem;
        }}
        .score-high {{ background: #10b981; color: #fff; }}
        .score-medium {{ background: #f59e0b; color: #fff; }}
        .score-low {{ background: #ef4444; color: #fff; }}
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }}
        .info-item {{
            background: rgba(255,255,255,0.05);
            padding: 1rem;
            border-radius: 8px;
        }}
        .info-label {{ color: #888; font-size: 0.8rem; text-transform: uppercase; }}
        .info-value {{ color: #fff; font-size: 1.1rem; margin-top: 0.25rem; }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.25rem;
            border-radius: 12px;
            text-align: center;
        }}
        .metric-value {{ font-size: 1.8rem; font-weight: bold; color: #fff; }}
        .metric-label {{ font-size: 0.8rem; color: rgba(255,255,255,0.8); margin-top: 0.25rem; }}
        .recommendation {{
            padding: 1rem 1.5rem;
            border-radius: 8px;
            margin-bottom: 1.5rem;
            font-weight: 500;
        }}
        .rec-hire {{ background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; }}
        .rec-consider {{ background: rgba(245, 158, 11, 0.2); border: 1px solid #f59e0b; }}
        .rec-reject {{ background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; }}
        .questions-section h3 {{ color: #667eea; margin-bottom: 1rem; }}
        .question-item {{
            background: rgba(255,255,255,0.03);
            padding: 1.25rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            border-left: 3px solid #667eea;
        }}
        .question-text {{ color: #fff; font-weight: 500; margin-bottom: 0.75rem; }}
        .answer-text {{ 
            color: #a0a0a0; 
            padding: 0.75rem;
            background: rgba(0,0,0,0.2);
            border-radius: 6px;
            margin-bottom: 0.5rem;
        }}
        .question-meta {{ display: flex; gap: 1.5rem; font-size: 0.85rem; color: #888; }}
        .videos-section {{
            margin-top: 1rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(255,255,255,0.1);
        }}
        .video-item {{
            display: inline-block;
            background: rgba(102, 126, 234, 0.2);
            padding: 0.5rem 1rem;
            border-radius: 20px;
            margin: 0.25rem;
            font-size: 0.85rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Interview Evaluation Report</h1>
            <p class="meta">Generated: {report['generated_at']} | Total Interviews: {report['total_interviews']}</p>
        </div>
"""
        
        for eval_data in report['evaluations']:
            info = eval_data['candidate_info']
            metrics = eval_data['metrics']
            score = metrics['overall_score']
            
            score_class = 'score-high' if score >= 60 else 'score-medium' if score >= 45 else 'score-low'
            rec_class = 'rec-hire' if score >= 60 else 'rec-consider' if score >= 45 else 'rec-reject'
            
            html_content += f"""
        <div class="candidate-card">
            <div class="candidate-header">
                <h2 class="candidate-name">👤 {info['name']}</h2>
                <span class="score-badge {score_class}">{score}/100</span>
            </div>
            
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">Candidate ID</div>
                    <div class="info-value">{info['id']}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Role</div>
                    <div class="info-value">{info['role']}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Department</div>
                    <div class="info-value">{info['department']}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Interview Type</div>
                    <div class="info-value">{info['interview_type']}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Interview Date</div>
                    <div class="info-value">{info['interview_date']}</div>
                </div>
            </div>
            
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-value">{metrics['answered_questions']}/{metrics['total_questions']}</div>
                    <div class="metric-label">Questions Answered</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{metrics['completion_rate']}%</div>
                    <div class="metric-label">Completion Rate</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{metrics['avg_duration_seconds']}s</div>
                    <div class="metric-label">Avg Response Time</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{metrics['avg_response_score']}</div>
                    <div class="metric-label">Response Quality</div>
                </div>
            </div>
            
            <div class="recommendation {rec_class}">
                🎯 {metrics['recommendation']}
            </div>
            
            <div class="questions-section">
                <h3>📝 Question Details</h3>
"""
            
            for i, q in enumerate(eval_data['questions']):
                answer = q.get('answer', '').strip() or "<em>No response recorded</em>"
                score_val = metrics['response_scores'][i] if i < len(metrics['response_scores']) else 0
                
                html_content += f"""
                <div class="question-item">
                    <div class="question-text">Q{q['question_number']}: {q['question']}</div>
                    <div class="answer-text">{answer}</div>
                    <div class="question-meta">
                        <span>⏱️ Duration: {q.get('duration_seconds', 0):.1f}s</span>
                        <span>📊 Score: {score_val}/100</span>
                    </div>
                </div>
"""
            
            if eval_data['video_files']:
                html_content += """
            <div class="videos-section">
                <h4>📹 Video Recordings</h4>
"""
                for video in eval_data['video_files']:
                    html_content += f"""
                <span class="video-item">🎥 {video['filename']} ({video['size_mb']} MB)</span>
"""
                html_content += """
            </div>
"""
            
            html_content += """
            </div>
        </div>
"""
        
        html_content += """
    </div>
</body>
</html>
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"[OK] HTML report saved to: {output_path}")
        return output_path


def main():
    # Fix encoding for Windows console
    import sys
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    
    parser = argparse.ArgumentParser(description='Flowmingo Interview Evaluation Report Generator')
    parser.add_argument('--candidate', '-c', type=str, help='Evaluate specific candidate by name')
    parser.add_argument('--output', '-o', type=str, help='Save report as HTML file')
    parser.add_argument('--recordings', '-r', type=str, default='recordings', help='Path to recordings directory')
    
    args = parser.parse_args()
    
    print("\n[SEARCH] Flowmingo Interview Evaluator")
    print("=" * 40)
    
    evaluator = InterviewEvaluator(args.recordings)
    report = evaluator.generate_report(args.candidate)
    
    if report:
        evaluator.print_report(report)
        
        if args.output:
            evaluator.save_html_report(report, args.output)
        else:
            # Auto-save HTML report
            evaluator.save_html_report(report, "interview_report.html")


if __name__ == "__main__":
    main()

