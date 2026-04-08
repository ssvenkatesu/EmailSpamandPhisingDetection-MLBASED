# Project Guidelines

## Code Style
- Use Python dataclasses for structured data (e.g., PredictionResult in model/predict.py)
- Follow sklearn conventions: BaseEstimator + TransformerMixin for custom transformers (e.g., SklearnTextCleaner)
- Combine subject and body as `f"{subject}\n\n{body}".strip()` for text input
- Normalize labels to lowercase: 'spam', 'phishing', 'safe'

## Architecture
This is an ML-based email classification system with 3 classes (spam, phishing, safe). Classification uses scikit-learn pipelines; LLM (Groq/Ollama) only provides explanations, never influences predictions.

Key components:
- `preprocessing/clean_text.py`: Text cleaning with NLTK (lemmatization, stopwords, char n-grams)
- `model/train.py`: Pipeline training with FeatureUnion (word + char TF-IDF) and hyperparameter tuning
- `model/predict.py`: Prediction interface returning structured results
- `llm/`: Explanation layer with fallback chain (Groq → Ollama → static message)
- `app.py`: Streamlit UI for interactive testing

See README.md for detailed architecture overview.

## Build and Test
Setup environment:
```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Train model:
```
python -m model.train --data data/emails.csv
```

Run UI:
```
streamlit run app.py
```

No automated tests yet; manually verify training creates model/model.pkl and metrics.json.

## Conventions
- Dataset format: CSV with 'subject', 'body', 'label' columns; labels normalized to lowercase
- Model selection by F1-macro score
- Hyperparameter tuning uses GridSearchCV with StratifiedKFold
- Graceful degradation for external dependencies (LLM APIs)
- Environment variables in .env (see .env.example); never commit .env

Potential pitfalls:
- NLTK data download on first run (~30s)
- Ensure all 3 labels present in dataset
- Ollama requires local setup if using fallback

For troubleshooting and usage, see README.md.