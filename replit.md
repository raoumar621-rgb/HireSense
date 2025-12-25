# Overview

This is Flowmingo Predictive Hiring Analytics, a machine learning-powered recruitment decision support system. The application extends Flowmingo's interview platform by adding predictive analytics to forecast candidate success based on interview performance data. Built with Streamlit, it provides an interactive dashboard for HR professionals to visualize hiring patterns, analyze candidate data, and make data-driven recruitment decisions. The system uses historical interview data (scores, sentiment analysis, response metrics) to train ML models that predict candidate success probability.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit web application framework
- **Visualization**: Plotly for interactive charts and graphs (Express and Graph Objects)
- **Layout**: Wide layout with expandable sidebar for navigation and controls
- **Styling**: Custom CSS injected via st.markdown for branded UI components

**Rationale**: Streamlit chosen for rapid prototyping and built-in data app capabilities. Plotly provides rich, interactive visualizations essential for analytics dashboards. This combination allows quick iteration without complex frontend setup.

## Machine Learning Pipeline
- **Models**: Scikit-learn based (Random Forest Classifier as primary, Logistic Regression as alternative)
- **Feature Engineering**: Standardized features using StandardScaler for normalization
- **Training**: Train-test split with cross-validation for model evaluation
- **Metrics**: Comprehensive evaluation (accuracy, precision, recall, F1, ROC-AUC)
- **Feature Importance**: Tracked for Random Forest to provide interpretability

**Rationale**: Random Forest selected as default due to ability to handle non-linear relationships and provide feature importance without assumptions about data distribution. Logistic Regression included as simpler baseline. StandardScaler ensures features on different scales contribute equally.

**Alternatives Considered**: Deep learning models were considered but rejected for this phase due to limited training data size (500 samples) and need for model interpretability in hiring context.

## Data Generation & Management
- **Synthetic Data**: NumPy-based data generation with realistic distributions
- **Feature Set**: Multi-dimensional candidate evaluation (communication, technical, problem-solving, domain knowledge, cultural fit, sentiment, interview duration, response metrics)
- **Caching**: Streamlit's `@st.cache_data` and `@st.cache_resource` decorators for performance optimization
- **Persistence**: Pickle-based model serialization (implied by import)

**Rationale**: Synthetic data generation allows development and testing without real candidate data, avoiding privacy concerns. Caching prevents expensive recomputation on every user interaction. Feature set designed to mirror real interview evaluation criteria.

## Component Structure
- **app.py**: Main Streamlit application and UI orchestration
- **data_generator.py**: Synthetic data generation with configurable parameters
- **ml_model.py**: `HiringPredictionModel` class encapsulating training, prediction, and evaluation logic
- **main.py**: Basic entry point (appears to be boilerplate)

**Design Pattern**: Separation of concerns - UI layer, data layer, and model layer are isolated for maintainability and testing.

# External Dependencies

## Python Libraries
- **streamlit**: Web application framework and UI components
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing and random data generation
- **plotly**: Interactive visualization library (express and graph_objects modules)
- **scikit-learn**: Machine learning library providing:
  - RandomForestClassifier and LogisticRegression models
  - train_test_split and cross_val_score for model validation
  - Evaluation metrics (accuracy, precision, recall, F1, ROC-AUC)
  - StandardScaler for feature preprocessing
- **pickle**: Model serialization (Python standard library)
- **datetime**: Date/time handling (Python standard library)

## Data Storage
- **Current State**: In-memory data storage with cached synthetic data generation
- **Future Consideration**: Application is designed to potentially integrate with Flowmingo's existing data storage, though current implementation uses simulated data

**Note**: No external databases, APIs, or third-party services are currently integrated. The system operates as a standalone analytics dashboard with synthetic data. Real deployment would require integration with Flowmingo's interview data storage system.

## Development Environment
- **Runtime**: Python 3.x (version not specified in files)
- **Package Management**: Standard pip-based dependency management (requirements file not provided in repository)