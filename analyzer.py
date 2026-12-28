import nltk
import numpy as np
import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
import re
import logging
from typing import List, Dict, Any, Tuple
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """Advanced sentiment analysis using multiple approaches"""
    
    def __init__(self):
        self.initialize_models()
        self.setup_preprocessing()
        
    def initialize_models(self):
        """Initialize all sentiment analysis models"""
        try:
            # VADER Sentiment Analyzer
            self.vader_analyzer = SentimentIntensityAnalyzer()
            
            # Hugging Face Transformers (multilingual: English, Hindi, Marathi, Hinglish)
            self.bert_analyzer = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                top_k=None
            )
            
            # Backup model
            self.distilbert_analyzer = None
            
            logger.info("Sentiment analysis models initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing transformer model: {str(e)}")
            self.bert_analyzer = None
            raise RuntimeError(f"Failed to load cardiffnlp/twitter-xlm-roberta-base-sentiment: {e}") from e
    
    def setup_preprocessing(self):
        """Setup text preprocessing components"""
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        from nltk.stem import WordNetLemmatizer
        
        try:
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.stop_words = set()
            self.lemmatizer = None
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for analysis"""
        if not text or not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions
        text = re.sub(r'@\w+', '', text)
        
        # Normalize whitespace while keeping Devanagari text, emojis, and punctuation
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def analyze_sentiment_vader(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using VADER"""
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            
            # Determine primary sentiment
            if scores['compound'] >= 0.05:
                sentiment = 'positive'
            elif scores['compound'] <= -0.05:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'
                
            return {
                'sentiment': sentiment,
                'confidence': abs(scores['compound']),
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu'],
                'compound': scores['compound']
            }
            
        except Exception as e:
            logger.error(f"VADER analysis error: {str(e)}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'positive': 0.0,
                'negative': 0.0,
                'neutral': 1.0,
                'compound': 0.0
            }
    
    def analyze_sentiment_textblob(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using TextBlob"""
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Determine sentiment
            if polarity > 0.1:
                sentiment = 'positive'
            elif polarity < -0.1:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'
                
            return {
                'sentiment': sentiment,
                'confidence': abs(polarity),
                'polarity': polarity,
                'subjectivity': subjectivity
            }
            
        except Exception as e:
            logger.error(f"TextBlob analysis error: {str(e)}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'polarity': 0.0,
                'subjectivity': 0.0
            }
    
    def analyze_sentiment_transformer(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using transformer models"""
        try:
            # Try BERT model first
            if self.bert_analyzer:
                results = self.bert_analyzer(text)
                
                # Process results
                sentiment_scores = {item['label'].lower(): item['score'] for item in results}
                
                # Determine primary sentiment
                primary_sentiment = max(sentiment_scores, key=sentiment_scores.get)
                confidence = sentiment_scores[primary_sentiment]
                
                return {
                    'sentiment': primary_sentiment,
                    'confidence': confidence,
                    'scores': sentiment_scores
                }
            
            # Fallback to DistilBERT
            elif self.distilbert_analyzer:
                results = self.distilbert_analyzer(text)
                
                sentiment_scores = {item['label'].lower(): item['score'] for item in results}
                primary_sentiment = max(sentiment_scores, key=sentiment_scores.get)
                confidence = sentiment_scores[primary_sentiment]
                
                return {
                    'sentiment': primary_sentiment,
                    'confidence': confidence,
                    'scores': sentiment_scores
                }
            
            else:
                return {
                    'sentiment': 'neutral',
                    'confidence': 0.0,
                    'scores': {}
                }
                
        except Exception as e:
            logger.error(f"Transformer analysis error: {str(e)}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {}
            }
    
    def ensemble_analysis(self, text: str) -> Dict[str, Any]:
        """Combine multiple sentiment analysis approaches"""
        processed_text = self.preprocess_text(text)
        
        if not processed_text:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'individual_scores': {},
                'text_length': 0
            }
        
        # Get results from all models
        vader_result = self.analyze_sentiment_vader(processed_text)
        textblob_result = self.analyze_sentiment_textblob(processed_text)
        transformer_result = self.analyze_sentiment_transformer(processed_text)
        
        # Combine results
        sentiments = [
            vader_result['sentiment'],
            textblob_result['sentiment'],
            transformer_result['sentiment']
        ]
        
        confidences = [
            vader_result['confidence'],
            textblob_result['confidence'],
            transformer_result['confidence']
        ]
        
        # Majority voting
        sentiment_counts = Counter(sentiments)
        final_sentiment = sentiment_counts.most_common(1)[0][0]
        
        # Average confidence
        avg_confidence = np.mean(confidences)
        
        # If there's a tie, use the model with highest confidence
        if sentiment_counts.most_common(1)[0][1] == 1:
            max_conf_idx = np.argmax(confidences)
            final_sentiment = sentiments[max_conf_idx]
        
        return {
            'sentiment': final_sentiment,
            'confidence': avg_confidence,
            'individual_scores': {
                'vader': vader_result,
                'textblob': textblob_result,
                'transformer': transformer_result
            },
            'text_length': len(processed_text),
            'original_text': text[:100] + '...' if len(text) > 100 else text
        }
    
    def is_spam(self, text: str) -> bool:
        """Detect obvious spam comments."""
        lower = text.lower().strip()
        if len(lower) < 2:
            return True
        spam_phrases = (
            "subscribe to my channel",
            "check my bio",
            "click here",
            "free money",
            "earn money",
            "whatsapp me",
            "dm for",
            "promo code",
        )
        if any(p in lower for p in spam_phrases):
            return True
        if len(re.findall(r'http\S+|www\.\S+', lower)) >= 2:
            return True
        return False

    def filter_duplicates_and_spam(
        self, results: List[Dict[str, Any]], similarity_threshold: float = 0.88
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Remove spam, exact duplicates, and near-duplicates; return filtered results and stats."""
        from difflib import SequenceMatcher

        has_sentiment = any("sentiment" in item for item in results)
        before_pct = {}
        if has_sentiment:
            before_summary = self.get_sentiment_summary(results)
            before_pct = {
                k: v["percentage"] for k, v in before_summary.items()
                if isinstance(v, dict) and "percentage" in v
            }

        seen_exact = set()
        kept_norm_texts: List[str] = []
        filtered: List[Dict[str, Any]] = []
        spam_removed = 0
        duplicates_removed = 0

        for item in results:
            raw_text = item.get("text", "")
            if self.is_spam(raw_text):
                spam_removed += 1
                continue

            norm = re.sub(r'\s+', ' ', raw_text.lower()).strip()
            if norm in seen_exact:
                duplicates_removed += 1
                continue

            is_near_dup = any(
                SequenceMatcher(None, norm, prev).ratio() >= similarity_threshold
                for prev in kept_norm_texts[-200:]
            )
            if is_near_dup:
                duplicates_removed += 1
                continue

            seen_exact.add(norm)
            kept_norm_texts.append(norm)
            filtered.append(item)

        after_pct = {}
        if has_sentiment and filtered:
            after_summary = self.get_sentiment_summary(filtered)
            after_pct = {
                k: v["percentage"] for k, v in after_summary.items()
                if isinstance(v, dict) and "percentage" in v
            }

        stats = {
            "original_count": len(results),
            "filtered_count": len(filtered),
            "spam_removed": spam_removed,
            "duplicates_removed": duplicates_removed,
            "total_removed": spam_removed + duplicates_removed,
            "before_filtering_percentages": before_pct,
            "after_filtering_percentages": after_pct,
        }
        self.last_filter_stats = stats
        return filtered, stats

    def analyze_bulk(self, data: List[Dict[str, Any]], batch_size: int = 16) -> List[Dict[str, Any]]:
        """Analyze sentiment for multiple texts in batches."""
        if not data:
            self.last_filter_stats = {}
            return []

        valid_items = [item for item in data if (item.get('text') or item.get('title') or item.get('description'))]
        cleaned_texts = [
            self.preprocess_text(item.get('text', '') or item.get('title', '') or item.get('description', ''))
            for item in valid_items
        ]

        if self.bert_analyzer is None:
            raise RuntimeError("Transformer model cardiffnlp/twitter-xlm-roberta-base-sentiment is not loaded.")

        batch_outputs = self.bert_analyzer(
            cleaned_texts, batch_size=batch_size, truncation=True, max_length=512
        )

        results: List[Dict[str, Any]] = []
        for idx, item in enumerate(valid_items):
            scores_list = batch_outputs[idx]
            if isinstance(scores_list, dict):
                scores_list = [scores_list]
            label_map = {s["label"].lower(): float(s["score"]) for s in scores_list}
            pos = label_map.get("positive", label_map.get("label_2", 0.0))
            neu = label_map.get("neutral", label_map.get("label_1", 0.0))
            neg = label_map.get("negative", label_map.get("label_0", 0.0))
            best = max(
                [("positive", pos), ("neutral", neu), ("negative", neg)],
                key=lambda x: x[1],
            )
            sentiment = best[0]
            confidence = best[1]
            compound = round(pos - neg, 4)

            enriched = dict(item)
            enriched.update(
                {
                    "sentiment": sentiment,
                    "confidence": round(float(confidence), 4),
                    "compound_score": float(compound),
                    "model_name": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
                }
            )
            results.append(enriched)

        return results
    
    def calculate_engagement(self, item: Dict[str, Any]) -> Dict[str, int]:
        """Calculate engagement metrics for a post"""
        engagement = {
            'likes': item.get('likes', 0) or item.get('score', 0),
            'shares': item.get('retweets', 0) or item.get('shares', 0),
            'comments': item.get('replies', 0) or item.get('num_comments', 0) or item.get('comments', 0),
            'views': item.get('views', 0)
        }
        
        # Calculate total engagement
        engagement['total'] = sum(engagement.values())
        
        return engagement
    
    def get_sentiment_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary statistics for sentiment analysis"""
        if not results:
            return {
                'total_analyzed': 0,
                'sentiment_distribution': {},
                'average_confidence': 0.0,
                'most_common_sentiment': 'neutral'
            }
        
        sentiments = [r['sentiment'] for r in results]
        confidences = [r['confidence'] for r in results]
        
        sentiment_counts = Counter(sentiments)
        total_count = len(results)
        
        sentiment_distribution = {
            sentiment: {
                'count': count,
                'percentage': round((count / total_count) * 100, 2)
            }
            for sentiment, count in sentiment_counts.items()
        }
        
        return {
            'total_analyzed': total_count,
            'sentiment_distribution': sentiment_distribution,
            'average_confidence': round(np.mean(confidences), 3),
            'most_common_sentiment': sentiment_counts.most_common(1)[0][0],
            'confidence_by_sentiment': {
                sentiment: round(np.mean([
                    r['confidence'] for r in results if r['sentiment'] == sentiment
                ]), 3)
                for sentiment in sentiment_counts.keys()
            }
        }
    
    def get_platform_breakdown(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get sentiment breakdown by platform"""
        platform_data = {}
        
        for result in results:
            platform = result.get('platform', 'unknown')
            
            if platform not in platform_data:
                platform_data[platform] = {
                    'total_posts': 0,
                    'sentiments': Counter(),
                    'total_engagement': 0,
                    'avg_confidence': []
                }
            
            platform_data[platform]['total_posts'] += 1
            platform_data[platform]['sentiments'][result['sentiment']] += 1
            platform_data[platform]['total_engagement'] += result.get('engagement', {}).get('total', 0)
            platform_data[platform]['avg_confidence'].append(result['confidence'])
        
        # Calculate averages
        for platform in platform_data:
            data = platform_data[platform]
            data['avg_confidence'] = round(np.mean(data['avg_confidence']), 3)
            data['avg_engagement'] = round(data['total_engagement'] / data['total_posts'], 2)
            
            # Convert Counter to regular dict with percentages
            total_posts = data['total_posts']
            sentiments_dict = {}
            for sentiment, count in data['sentiments'].items():
                sentiments_dict[sentiment] = {
                    'count': count,
                    'percentage': round((count / total_posts) * 100, 2)
                }
            data['sentiments'] = sentiments_dict
        
        return platform_data
    
    def extract_trending_keywords(self, data: List[Dict[str, Any]], top_n: int = 20) -> List[Dict[str, Any]]:
        """Extract trending keywords from the collected data"""
        try:
            # Combine all text
            all_text = []
            for item in data:
                text = item.get('text', '') or item.get('title', '') or item.get('description', '')
                if text:
                    all_text.append(self.preprocess_text(text))
            
            if not all_text:
                return []
            
            # Use TF-IDF to find important terms
            vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2
            )
            
            tfidf_matrix = vectorizer.fit_transform(all_text)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Get top keywords
            keyword_scores = list(zip(feature_names, mean_scores))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            trending_keywords = []
            for keyword, score in keyword_scores[:top_n]:
                trending_keywords.append({
                    'keyword': keyword,
                    'relevance_score': round(score, 4),
                    'frequency': sum(1 for text in all_text if keyword in text.lower())
                })
            
            return trending_keywords
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return []
    
    def calculate_accuracy_score(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute average confidence across analyzed results (replaces accuracy)."""
        if not results:
            return {'average_confidence': 0.0, 'label': 'Average Confidence'}
        avg_confidence = float(np.mean([float(r.get('confidence', 0.0)) for r in results]))
        return {
            'average_confidence': round(avg_confidence, 4),
            'label': 'Average Confidence',
        }
    
    def generate_recommendations(self, results: List[Dict[str, Any]]) -> List[str]:
        """Generate recommendations based on sentiment analysis"""
        if not results:
            return ["No data available for analysis"]
        
        recommendations = []
        
        # Get summary statistics
        summary = self.get_sentiment_summary(results)
        platform_breakdown = self.get_platform_breakdown(results)
        
        # Overall sentiment recommendation
        most_common = summary['most_common_sentiment']
        if most_common == 'positive':
            recommendations.append("✅ Overall sentiment is positive. Consider amplifying positive messages.")
        elif most_common == 'negative':
            recommendations.append("⚠️ Overall sentiment is negative. Consider addressing concerns or improving messaging.")
        else:
            recommendations.append("ℹ️ Overall sentiment is neutral. There's room for improvement in engagement.")
        
        # Platform-specific recommendations
        if len(platform_breakdown) > 1:
            best_platform = max(platform_breakdown.items(), 
                              key=lambda x: x[1]['sentiments'].get('positive', {}).get('percentage', 0))
            worst_platform = min(platform_breakdown.items(), 
                                key=lambda x: x[1]['sentiments'].get('positive', {}).get('percentage', 0))
            
            recommendations.append(f"📱 {best_platform[0].title()} shows the most positive sentiment. Consider focusing efforts here.")
            recommendations.append(f"📉 {worst_platform[0].title()} shows less positive sentiment. May need attention.")
        
        # Confidence-based recommendations
        if summary['average_confidence'] < 0.5:
            recommendations.append("🔍 Low confidence in sentiment analysis. Consider collecting more data or reviewing content quality.")
        
        return recommendations
