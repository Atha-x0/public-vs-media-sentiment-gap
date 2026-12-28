import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from wordcloud import WordCloud
import base64
import io
import json
from datetime import datetime
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class DataVisualizer:
    """Create visualizations for sentiment analysis results"""
    
    def __init__(self):
        self.setup_style()
        
    def setup_style(self):
        """Setup visualization styles"""
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Color scheme for sentiments
        self.sentiment_colors = {
            'positive': '#2E8B57',  # Sea Green
            'negative': '#DC143C',  # Crimson
            'neutral': '#4682B4'    # Steel Blue
        }
        
        # Platform colors
        self.platform_colors = {
            'twitter': '#1DA1F2',
            'reddit': '#FF4500',
            'youtube': '#FF0000',
            'instagram': '#E4405F',
            'facebook': '#1877F2',
            'google_news': '#4285F4'
        }
    
    def create_sentiment_pie_chart(self, sentiment_data: Dict[str, Any]) -> str:
        """Create a pie chart showing sentiment distribution"""
        try:
            sentiments = []
            counts = []
            colors = []
            
            for sentiment, data in sentiment_data.items():
                sentiments.append(sentiment.title())
                counts.append(data['count'])
                colors.append(self.sentiment_colors.get(sentiment, '#gray'))
            
            fig = go.Figure(data=[go.Pie(
                labels=sentiments,
                values=counts,
                hole=0.3,
                marker=dict(colors=colors),
                textinfo='label+percent',
                textfont_size=12
            )])
            
            fig.update_layout(
                title="Sentiment Distribution",
                font_size=14,
                height=400,
                showlegend=True,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating pie chart: {str(e)}")
            return "{}"
    
    def create_platform_comparison(self, platform_data: Dict[str, Any]) -> str:
        """Create a bar chart comparing sentiment across platforms"""
        try:
            platforms = []
            positive_counts = []
            negative_counts = []
            neutral_counts = []
            
            for platform, data in platform_data.items():
                platforms.append(platform.title())
                sentiments = data.get('sentiments', {})
                positive_counts.append(sentiments.get('positive', {}).get('count', 0))
                negative_counts.append(sentiments.get('negative', {}).get('count', 0))
                neutral_counts.append(sentiments.get('neutral', {}).get('count', 0))
            
            fig = go.Figure(data=[
                go.Bar(name='Positive', x=platforms, y=positive_counts, 
                      marker_color=self.sentiment_colors['positive']),
                go.Bar(name='Negative', x=platforms, y=negative_counts,
                      marker_color=self.sentiment_colors['negative']),
                go.Bar(name='Neutral', x=platforms, y=neutral_counts,
                      marker_color=self.sentiment_colors['neutral'])
            ])
            
            fig.update_layout(
                title="Sentiment by Platform",
                xaxis_title="Platform",
                yaxis_title="Number of Posts",
                barmode='stack',
                height=400,
                font_size=12,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating platform comparison: {str(e)}")
            return "{}"
    
    def create_confidence_histogram(self, results: List[Dict[str, Any]]) -> str:
        """Create a histogram showing confidence score distribution"""
        try:
            confidences = [r['confidence'] for r in results if 'confidence' in r]
            
            if not confidences:
                return "{}"
            
            fig = go.Figure(data=[go.Histogram(
                x=confidences,
                nbinsx=20,
                marker_color='lightblue',
                opacity=0.7
            )])
            
            fig.update_layout(
                title="Confidence Score Distribution",
                xaxis_title="Confidence Score",
                yaxis_title="Frequency",
                height=400,
                font_size=12,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating confidence histogram: {str(e)}")
            return "{}"
    
    def create_engagement_vs_sentiment(self, results: List[Dict[str, Any]]) -> str:
        """Create scatter plot of engagement vs sentiment"""
        try:
            sentiments = []
            engagements = []
            platforms = []
            texts = []
            
            for result in results:
                if 'engagement' in result and 'sentiment' in result:
                    sentiments.append(result['sentiment'])
                    engagements.append(result['engagement'].get('total', 0))
                    platforms.append(result.get('platform', 'unknown'))
                    # Truncate text for hover
                    text = result.get('text', '')[:100] + '...' if len(result.get('text', '')) > 100 else result.get('text', '')
                    texts.append(text)
            
            if not sentiments:
                return "{}"
            
            # Create a numeric mapping for sentiments
            sentiment_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
            y_values = [sentiment_mapping.get(s, 1) for s in sentiments]
            
            fig = go.Figure(data=go.Scatter(
                x=engagements,
                y=y_values,
                mode='markers',
                marker=dict(
                    size=8,
                    color=[self.sentiment_colors.get(s, 'gray') for s in sentiments],
                    opacity=0.6
                ),
                text=texts,
                hovertemplate='<b>Engagement:</b> %{x}<br><b>Sentiment:</b> %{text}<extra></extra>'
            ))
            
            fig.update_layout(
                title="Engagement vs Sentiment",
                xaxis_title="Total Engagement",
                yaxis_title="Sentiment",
                yaxis=dict(
                    tickmode='array',
                    tickvals=[0, 1, 2],
                    ticktext=['Negative', 'Neutral', 'Positive']
                ),
                height=400,
                font_size=12,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating engagement scatter plot: {str(e)}")
            return "{}"
    
    def create_word_cloud(self, data: List[Dict[str, Any]], sentiment_filter: str = None) -> str:
        """Create a word cloud from the text data"""
        try:
            # Collect text data
            all_text = []
            for item in data:
                if sentiment_filter and item.get('sentiment') != sentiment_filter:
                    continue
                
                text = item.get('text', '') or item.get('title', '') or item.get('description', '')
                if text:
                    all_text.append(text)
            
            if not all_text:
                return ""
            
            # Combine all text
            combined_text = ' '.join(all_text)
            
            # Create word cloud
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color='white',
                max_words=100,
                relative_scaling=0.5,
                colormap='viridis'
            ).generate(combined_text)
            
            # Convert to base64 string
            img_buffer = io.BytesIO()
            wordcloud.to_image().save(img_buffer, format='PNG')
            img_str = base64.b64encode(img_buffer.getvalue()).decode()
            
            return f"data:image/png;base64,{img_str}"
            
        except Exception as e:
            logger.error(f"Error creating word cloud: {str(e)}")
            return ""
    
    def create_timeline_chart(self, results: List[Dict[str, Any]]) -> str:
        """Create a timeline chart showing sentiment over time"""
        try:
            # Group data by date and sentiment
            date_sentiment_counts = {}
            
            for result in results:
                created_at = result.get('created_at')
                if not created_at:
                    continue
                
                try:
                    date = datetime.fromisoformat(created_at.replace('Z', '+00:00')).date()
                    sentiment = result.get('sentiment', 'neutral')
                    
                    if date not in date_sentiment_counts:
                        date_sentiment_counts[date] = {'positive': 0, 'negative': 0, 'neutral': 0}
                    
                    date_sentiment_counts[date][sentiment] += 1
                    
                except:
                    continue
            
            if not date_sentiment_counts:
                return "{}"
            
            # Convert to lists for plotting
            dates = sorted(date_sentiment_counts.keys())
            positive_counts = [date_sentiment_counts[date]['positive'] for date in dates]
            negative_counts = [date_sentiment_counts[date]['negative'] for date in dates]
            neutral_counts = [date_sentiment_counts[date]['neutral'] for date in dates]
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=dates, y=positive_counts,
                mode='lines+markers',
                name='Positive',
                line=dict(color=self.sentiment_colors['positive']),
                fill='tonexty'
            ))
            
            fig.add_trace(go.Scatter(
                x=dates, y=negative_counts,
                mode='lines+markers',
                name='Negative',
                line=dict(color=self.sentiment_colors['negative']),
                fill='tonexty'
            ))
            
            fig.add_trace(go.Scatter(
                x=dates, y=neutral_counts,
                mode='lines+markers',
                name='Neutral',
                line=dict(color=self.sentiment_colors['neutral']),
                fill='tonexty'
            ))
            
            fig.update_layout(
                title="Sentiment Timeline",
                xaxis_title="Date",
                yaxis_title="Number of Posts",
                height=400,
                font_size=12,
                margin=dict(t=50, b=50, l=50, r=50),
                hovermode='x unified'
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating timeline chart: {str(e)}")
            return "{}"
    
    def create_top_keywords_chart(self, keywords: List[Dict[str, Any]]) -> str:
        """Create a bar chart of top keywords"""
        try:
            if not keywords:
                return "{}"
            
            # Get top 15 keywords
            top_keywords = keywords[:15]
            
            words = [kw['keyword'] for kw in top_keywords]
            scores = [kw['relevance_score'] for kw in top_keywords]
            
            fig = go.Figure(data=[go.Bar(
                y=words[::-1],  # Reverse for better visualization
                x=scores[::-1],
                orientation='h',
                marker_color='lightcoral'
            )])
            
            fig.update_layout(
                title="Top Trending Keywords",
                xaxis_title="Relevance Score",
                yaxis_title="Keywords",
                height=500,
                font_size=12,
                margin=dict(t=50, b=50, l=100, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating keywords chart: {str(e)}")
            return "{}"
    
    def create_platform_engagement_chart(self, platform_data: Dict[str, Any]) -> str:
        """Create a chart showing average engagement by platform"""
        try:
            platforms = []
            avg_engagements = []
            colors = []
            
            for platform, data in platform_data.items():
                platforms.append(platform.title())
                avg_engagements.append(data.get('avg_engagement', 0))
                colors.append(self.platform_colors.get(platform, 'gray'))
            
            fig = go.Figure(data=[go.Bar(
                x=platforms,
                y=avg_engagements,
                marker_color=colors,
                text=avg_engagements,
                texttemplate='%{text:.1f}',
                textposition='outside'
            )])
            
            fig.update_layout(
                title="Average Engagement by Platform",
                xaxis_title="Platform",
                yaxis_title="Average Engagement",
                height=400,
                font_size=12,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating engagement chart: {str(e)}")
            return "{}"
    
    def generate_all_visualizations(self, results: List[Dict[str, Any]]) -> Dict[str, str]:
        """Generate all visualizations and return as JSON strings"""
        if not results:
            return {}
        
        # Calculate summary data
        from analyzer import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        
        sentiment_summary = analyzer.get_sentiment_summary(results)
        platform_breakdown = analyzer.get_platform_breakdown(results)
        trending_keywords = analyzer.extract_trending_keywords(
            [{'text': r.get('text', '')} for r in results]
        )
        
        visualizations = {}
        
        try:
            # Sentiment pie chart
            visualizations['sentiment_pie'] = self.create_sentiment_pie_chart(
                sentiment_summary['sentiment_distribution']
            )
            
            # Platform comparison
            visualizations['platform_comparison'] = self.create_platform_comparison(platform_breakdown)
            
            # Confidence histogram
            visualizations['confidence_histogram'] = self.create_confidence_histogram(results)
            
            # Engagement vs sentiment
            visualizations['engagement_scatter'] = self.create_engagement_vs_sentiment(results)
            
            # Timeline chart
            visualizations['timeline'] = self.create_timeline_chart(results)
            
            # Top keywords
            visualizations['keywords_chart'] = self.create_top_keywords_chart(trending_keywords)
            
            # Platform engagement
            visualizations['platform_engagement'] = self.create_platform_engagement_chart(platform_breakdown)
            
            # Word clouds for each sentiment
            visualizations['wordcloud_positive'] = self.create_word_cloud(results, 'positive')
            visualizations['wordcloud_negative'] = self.create_word_cloud(results, 'negative')
            visualizations['wordcloud_all'] = self.create_word_cloud(results)
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {str(e)}")
        
        return visualizations
    
    def generate_comparison_visualization(self, comparison_data: List[Dict[str, Any]]) -> str:
        """Generate a comparison chart for multiple topics"""
        try:
            topics = []
            positive_percentages = []
            negative_percentages = []
            neutral_percentages = []
            
            for data in comparison_data:
                topics.append(data['topic'])
                sentiment_dist = data['sentiment_summary']['sentiment_distribution']
                
                positive_percentages.append(sentiment_dist.get('positive', {}).get('percentage', 0))
                negative_percentages.append(sentiment_dist.get('negative', {}).get('percentage', 0))
                neutral_percentages.append(sentiment_dist.get('neutral', {}).get('percentage', 0))
            
            fig = go.Figure(data=[
                go.Bar(name='Positive', x=topics, y=positive_percentages,
                      marker_color=self.sentiment_colors['positive']),
                go.Bar(name='Negative', x=topics, y=negative_percentages,
                      marker_color=self.sentiment_colors['negative']),
                go.Bar(name='Neutral', x=topics, y=neutral_percentages,
                      marker_color=self.sentiment_colors['neutral'])
            ])
            
            fig.update_layout(
                title="Topic Sentiment Comparison",
                xaxis_title="Topics",
                yaxis_title="Percentage",
                barmode='stack',
                height=400,
                font_size=12,
                margin=dict(t=50, b=50, l=50, r=50)
            )
            
            return fig.to_json()
            
        except Exception as e:
            logger.error(f"Error creating comparison visualization: {str(e)}")
            return "{}"
