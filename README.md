# Public vs Media Sentiment Gap (India)

A Flask web application that compares **Public sentiment** (YouTube comments) against **Media sentiment** (Google News India RSS headlines) for trending topics in India, plus CSV upload/export.

## Setup Steps

1. **Create and activate a virtual environment** (Python 3.10+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure environment variables** in `.env`:
   ```env
   YOUTUBE_API_KEY=your_youtube_data_api_v3_key
   FLASK_SECRET_KEY=your_secret_key
   ```
4. **Run the app**:
   ```powershell
   python app1.py
   ```
   Open `http://localhost:5000` in your browser.
5. **Run unit tests**:
   ```powershell
   pytest tests/test_gap_metrics.py -v
   ```
6. **Evaluate VADER vs Transformer on your own labeled data**:
   ```powershell
   python evaluate.py export --topic "Cricket India" --output evaluation_sample.csv --limit 200
   # Fill the 'label' column (positive/neutral/negative), then:
   python evaluate.py compare --input evaluation_sample.csv
   ```

## Architecture

- `app1.py`: Flask server exposing `/`, `/api/search`, `/api/upload-csv`, `/api/history`, `/api/platform-stats`, `/api/sentiment-trends`, `/api/compare`, and `/api/export`.
- `social_media_collector.py`:
  - **YouTube Data API v3**: Searches up to 25 candidate videos (`regionCode=IN`) and fetches up to 100 comments per video across up to 10 comment-enabled videos, handling `commentsDisabled` and `quotaExceeded` errors.
  - **Google News India RSS**: Fetches headlines, dates, and links in English (`en-IN`), Hindi (`hi-IN`), and Marathi (`mr-IN`) without downloading full articles.
  - **CSV validation**: Validates required columns (`platform`, `id`, `text`, `created_at`, `url`).
- `analyzer.py`: Uses `cardiffnlp/twitter-xlm-roberta-base-sentiment` in batches (with VADER fallback), preserves Devanagari text and emojis, filters spam and exact/near-duplicates, and reports average confidence.
- `gap_metrics.py`: Computes net sentiment (`positive% - negative%`), Gap Score (`YouTube net - News net`, or `"not enough data"` if either source has `< 30` items), daily timeline with `>= 25` point shift flags (`>= 20` items/day), and separate YouTube/News keywords.
- `database/db_manager.py`: SQLite storage in `data/sentiment.db`.
- `templates/index.html`: Mobile-friendly dashboard with XSS-safe rendering.

## Honest Limitations

- **YouTube API quota & disabled comments**: YouTube Data API v3 has a daily quota limit, and many official news/sports channels disable comments.
- **Transformer model size & tokenizer**: `cardiffnlp/twitter-xlm-roberta-base-sentiment` (~1.1 GB) requires `sentencepiece` or `tiktoken` and internet access on first run; if it fails to load, the app falls back to VADER, which is English-only and scores Hindi/Marathi/Hinglish as neutral.
- **Headline-only media sentiment**: Google News RSS provides headlines only, not full article bodies.
- **No ground-truth accuracy**: The app reports model *average confidence*, not true accuracy, unless you manually label data and run `evaluate.py compare`.
