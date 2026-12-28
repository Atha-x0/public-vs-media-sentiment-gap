import csv
import io
import logging
import os
import re
import ssl
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Tuple
from urllib.parse import quote_plus

import feedparser
import httplib2
import requests
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

REQUEST_TIMEOUT_SECONDS = 15

logger = logging.getLogger(__name__)

INDIA_NEWS_FEEDS = {
    "en": "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en",
    "hi": "https://news.google.com/rss/search?q={query}&hl=hi-IN&gl=IN&ceid=IN:hi",
    "mr": "https://news.google.com/rss/search?q={query}&hl=mr-IN&gl=IN&ceid=IN:mr",
}

REQUIRED_CSV_FIELDS = {"platform", "id", "text", "created_at", "url"}


def _is_within_days(date_str: str, days: int) -> bool:
    """Return True if date_str is within the last `days` days (UTC)."""
    if not date_str:
        return False
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    s = str(date_str).strip()
    dt = None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        try:
            dt = parsedate_to_datetime(s)
        except Exception:
            return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt >= cutoff


TOPIC_SYNONYMS = {
    "evm": ["evm", "ईवीएम", "voting machine", "मतदान यंत्र"],
    "bjp": ["bjp", "भाजपा", "भारतीय जनता पार्टी"],
    "congress": ["congress", "कांग्रेस", "काँग्रेस"],
    "election": ["election", "elections", "चुनाव", "निवडणूक"],
    "budget": ["budget", "बजट", "अर्थसंकल्प"],
    "cricket": ["cricket", "क्रिकेट"],
}


ENTERTAINMENT_OR_UNRELATED = (
    "bigg boss", "bigboss", "big boss", "reality show", "ssd", "nvme",
    "ethereum", "virtual machine", "earned value",
)


def _video_matches_topic(title: str, description: str, topic: str) -> Tuple[bool, str]:
    """Keep a video only if its title or description matches the topic (excluding entertainment/unrelated)."""
    haystack = f"{title} {description}".lower()
    for bad in ENTERTAINMENT_OR_UNRELATED:
        if bad in haystack:
            return False, f"rejected: entertainment/unrelated ('{bad}')"

    tokens = [t.strip().lower() for t in re.split(r"\s+", topic) if len(t.strip()) >= 2]
    expanded = set(tokens)
    for tok in tokens:
        if tok in TOPIC_SYNONYMS:
            expanded.update(TOPIC_SYNONYMS[tok])

    for term in sorted(expanded):
        if term in haystack:
            return True, f"matched '{term}'"
    return False, "rejected: no topic term matched"


class SocialMediaCollector:
    """Collects Public (YouTube comments) and Media (Google News India RSS) data."""

    def __init__(self):
        self.api_key = os.getenv("YOUTUBE_API_KEY")
        self._thread_local = threading.local()
        self.youtube = None
        self.last_warnings: List[str] = []
        self.kept_videos: List[Dict[str, str]] = []
        self.rejected_videos: List[Dict[str, str]] = []
        self.last_counts: Dict[str, int] = {}
        self.initialize_apis()

    def _get_youtube_client(self):
        """Return a thread-local YouTube client with request timeout (httplib2 is not thread-safe)."""
        if not self.api_key:
            return None
        client = getattr(self._thread_local, "youtube", None)
        if client is None:
            http = httplib2.Http(timeout=REQUEST_TIMEOUT_SECONDS)
            client = build("youtube", "v3", developerKey=self.api_key, http=http)
            self._thread_local.youtube = client
        return client

    def initialize_apis(self):
        """Initialize YouTube API client if key is configured."""
        self.api_key = os.getenv("YOUTUBE_API_KEY")
        if self.api_key:
            try:
                self.youtube = self._get_youtube_client()
            except Exception as e:
                logger.error(f"Error initializing YouTube API: {str(e)}")
                self.youtube = None
        else:
            logger.warning("YOUTUBE_API_KEY not set; YouTube comment collection disabled.")

    def collect_youtube_comments(
        self, topic: str, max_videos: int = 10, max_comments_per_video: int = 100, days: int = 30
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Collect YouTube comments (opinions only) for up to 10 videos, up to 100 comments each."""
        warnings: List[str] = []
        yt_client = self._get_youtube_client()
        if not yt_client:
            warnings.append("YouTube API key not configured; YouTube comments skipped.")
            return [], warnings

        max_videos = min(max_videos, 10)
        results: List[Dict[str, Any]] = []
        comments_fetched_raw = 0
        comments_date_filtered = 0

        try:
            published_after = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
            search_response = (
                yt_client.search()
                .list(
                    q=topic,
                    part="id,snippet",
                    type="video",
                    regionCode="IN",
                    publishedAfter=published_after,
                    maxResults=25,
                )
                .execute()
            )

            self.kept_videos = []
            self.rejected_videos = []
            video_ids = []
            for item in search_response.get("items", []):
                vid = item.get("id", {}).get("videoId")
                if not vid:
                    continue
                snip = item.get("snippet", {})
                v_title = snip.get("title", "")
                v_desc = snip.get("description", "")
                matched, reason = _video_matches_topic(v_title, v_desc, topic)
                if matched:
                    video_ids.append((vid, v_title))
                    self.kept_videos.append({"title": v_title, "reason": reason})
                else:
                    self.rejected_videos.append({"title": v_title, "reason": reason})

            videos_with_comments = 0
            for vid, v_title in video_ids:
                if videos_with_comments >= max_videos:
                    break
                fetched_for_video = 0
                next_page_token = None

                while fetched_for_video < max_comments_per_video:
                    page_size = min(50, max_comments_per_video - fetched_for_video)
                    comments_resp = None
                    for attempt in range(3):
                        try:
                            req = yt_client.commentThreads().list(
                                part="snippet",
                                videoId=vid,
                                maxResults=page_size,
                                textFormat="plainText",
                                order="relevance",
                                pageToken=next_page_token,
                            )
                            comments_resp = req.execute()
                            break
                        except HttpError as he:
                            err_str = str(he)
                            if "commentsDisabled" in err_str:
                                warnings.append(f"Comments disabled for YouTube video {vid}.")
                                comments_resp = None
                                break
                            if "quotaExceeded" in err_str or "dailyLimitExceeded" in err_str:
                                warnings.append("YouTube API quota exceeded.")
                                return results, warnings
                            if he.resp.status >= 500 and attempt < 2:
                                time.sleep(2 ** attempt)
                                continue
                            warnings.append(f"YouTube HTTP error on video {vid}: {he.resp.status}")
                            comments_resp = None
                            break
                        except (ssl.SSLError, OSError) as net_err:
                            if attempt < 2:
                                time.sleep(2 ** attempt)
                                continue
                            logger.error(f"SSL/Network error on video {vid}:\n{traceback.format_exc()}")
                            warnings.append(f"SSL/Network error on video {vid}: {net_err}")
                            comments_resp = None
                            break
                        except Exception as e:
                            logger.error(f"Error fetching comments for video {vid}:\n{traceback.format_exc()}")
                            warnings.append(f"Error fetching comments for video {vid}: {str(e)}")
                            comments_resp = None
                            break

                    if comments_resp is None:
                        break

                    items = comments_resp.get("items", [])
                    if not items:
                        break

                    for item in items:
                        comments_fetched_raw += 1
                        snippet = item["snippet"]["topLevelComment"]["snippet"]
                        published_at = snippet.get("publishedAt", "")
                        if not _is_within_days(published_at, days):
                            comments_date_filtered += 1
                            continue
                        results.append(
                            {
                                "platform": "youtube",
                                "source_type": "public",
                                "id": item.get("id", ""),
                                "video_title": v_title,
                                "text": snippet.get("textDisplay", ""),
                                "created_at": published_at,
                                "url": f"https://www.youtube.com/watch?v={vid}",
                            }
                        )
                        fetched_for_video += 1
                        if fetched_for_video >= max_comments_per_video:
                            break

                    next_page_token = comments_resp.get("nextPageToken")
                    if not next_page_token:
                        break

                if fetched_for_video > 0:
                    videos_with_comments += 1

        except HttpError as he:
            err_str = str(he)
            if "quotaExceeded" in err_str or "dailyLimitExceeded" in err_str:
                warnings.append("YouTube API quota exceeded.")
            else:
                warnings.append(f"YouTube search failed: HTTP {he.resp.status}")
        except Exception as e:
            warnings.append(f"YouTube collection failed: {str(e)}")

        self.last_counts = {
            "videos_found": len(self.kept_videos) + len(self.rejected_videos),
            "videos_kept": len(self.kept_videos),
            "videos_rejected": len(self.rejected_videos),
            "comments_fetched": comments_fetched_raw,
            "comments_date_filtered": comments_date_filtered,
            "comments_kept": len(results),
        }
        return results, warnings

    def collect_google_news(
        self, topic: str, languages: Tuple[str, ...] = ("en", "hi", "mr"), limit_per_lang: int = 20, days: int = 30
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Collect Google News India RSS headlines (no full article download) in en, hi, mr."""
        results: List[Dict[str, Any]] = []
        warnings: List[str] = []
        encoded_topic = quote_plus(f"{topic} when:{days}d")

        for lang in languages:
            template = INDIA_NEWS_FEEDS.get(lang)
            if not template:
                continue
            url = template.format(query=encoded_topic)
            try:
                resp = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
                resp.raise_for_status()
                feed = feedparser.parse(resp.content)
                if getattr(feed, "bozo", False) and not feed.entries:
                    warnings.append(f"Google News RSS ({lang}) failed to parse.")
                    continue

                lang_count = 0
                for idx, entry in enumerate(feed.entries):
                    if lang_count >= limit_per_lang:
                        break
                    raw_title = (entry.get("title") or "").strip()
                    title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip()
                    published = entry.get("published", "")
                    if not title or not _is_within_days(published, days):
                        continue
                    lang_count += 1
                    results.append(
                        {
                            "platform": "google_news",
                            "source_type": "media",
                            "id": entry.get("id") or entry.get("link") or f"gn-{lang}-{idx}",
                            "text": title,
                            "created_at": entry.get("published", datetime.now().isoformat()),
                            "url": entry.get("link", ""),
                            "language": lang,
                        }
                    )
            except Exception as e:
                warnings.append(f"Google News ({lang}) error: {str(e)}")

        return results, warnings

    def parse_and_validate_csv(self, csv_content: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Parse and validate CSV with required fields: platform, id, text, created_at, url."""
        reader = csv.DictReader(io.StringIO(csv_content))
        if not reader.fieldnames:
            raise ValueError("CSV file is empty or missing header row.")

        header_set = {h.strip() for h in reader.fieldnames if h}
        missing = REQUIRED_CSV_FIELDS - header_set
        if missing:
            raise ValueError(f"CSV missing required columns: {', '.join(sorted(missing))}")

        records: List[Dict[str, Any]] = []
        warnings: List[str] = []

        for row_num, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            platform = (row.get("platform") or "").strip().lower()
            item_id = (row.get("id") or "").strip()
            created_at = (row.get("created_at") or "").strip()
            url = (row.get("url") or "").strip()

            if not text or not platform:
                warnings.append(f"Skipped row {row_num}: missing text or platform.")
                continue

            source_type = "media" if platform in ("google_news", "news", "media") else "public"
            records.append(
                {
                    "platform": platform,
                    "source_type": source_type,
                    "id": item_id or f"csv-{row_num}",
                    "text": text,
                    "created_at": created_at or datetime.now().isoformat(),
                    "url": url,
                }
            )

        if not records:
            raise ValueError("No valid rows found in CSV.")

        return records, warnings

    def collect_all_platforms(self, topic: str, limit: int = 50, days: int = 30) -> List[Dict[str, Any]]:
        """Collect YouTube comments and Google News India headlines; if one fails, return the other with a warning."""
        self.last_warnings = []
        yt_data, yt_warnings = self.collect_youtube_comments(topic, days=days)
        news_data, news_warnings = self.collect_google_news(topic, days=days)
        self.last_warnings = yt_warnings + news_warnings
        return yt_data + news_data

    def collect_sample_data(self, topic: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Smaller collection for topic comparison."""
        self.last_warnings = []
        yt_data, yt_warnings = self.collect_youtube_comments(topic, max_videos=3, max_comments_per_video=10)
        news_data, news_warnings = self.collect_google_news(topic, limit_per_lang=5)
        self.last_warnings = yt_warnings + news_warnings
        return yt_data + news_data

    def collect_youtube_incremental(
        self, topic: str, db_manager: Any, video_search_interval_seconds: int = 10800, max_videos: int = 10
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Re-check saved videos newest-first; search new videos at most every 3 hours; add only unseen comments."""
        warnings: List[str] = []
        if not self.youtube:
            warnings.append("YouTube API key not configured; YouTube comments skipped.")
            return [], warnings

        saved_videos = db_manager.get_tracked_videos(topic)
        last_search_str = db_manager.get_last_video_search_at(topic)
        need_search = not saved_videos
        if last_search_str:
            try:
                elapsed = (datetime.now() - datetime.fromisoformat(last_search_str)).total_seconds()
                if elapsed >= video_search_interval_seconds:
                    need_search = True
            except Exception:
                need_search = True

        if need_search:
            try:
                search_resp = (
                    self.youtube.search()
                    .list(q=topic, part="id", type="video", regionCode="IN", maxResults=25)
                    .execute()
                )
                new_vids = [
                    item["id"]["videoId"]
                    for item in search_resp.get("items", [])
                    if item.get("id", {}).get("videoId")
                ][:max_videos]
                if new_vids:
                    db_manager.save_tracked_videos(topic, new_vids)
                    saved_videos = db_manager.get_tracked_videos(topic)
                db_manager.set_last_video_search_at(topic, datetime.now().isoformat())
            except HttpError as he:
                if "quotaExceeded" in str(he) or "dailyLimitExceeded" in str(he):
                    warnings.append("YouTube API quota exceeded during video search.")
                else:
                    warnings.append(f"YouTube search HTTP error: {he.resp.status}")
            except Exception as e:
                warnings.append(f"YouTube search error: {str(e)}")

        seen_ids = db_manager.get_seen_comment_ids(topic)
        new_comments: List[Dict[str, Any]] = []

        for vid in saved_videos[:max_videos]:
            try:
                resp = (
                    self.youtube.commentThreads()
                    .list(part="snippet", videoId=vid, maxResults=50, textFormat="plainText", order="time")
                    .execute()
                )
                for item in resp.get("items", []):
                    cid = item.get("id", "")
                    if not cid or cid in seen_ids:
                        continue
                    snippet = item["snippet"]["topLevelComment"]["snippet"]
                    new_comments.append(
                        {
                            "platform": "youtube",
                            "source_type": "public",
                            "id": cid,
                            "video_id": vid,
                            "text": snippet.get("textDisplay", ""),
                            "created_at": snippet.get("publishedAt", datetime.now().isoformat()),
                            "url": f"https://www.youtube.com/watch?v={vid}",
                        }
                    )
                    seen_ids.add(cid)
            except HttpError as he:
                err_str = str(he)
                if "commentsDisabled" in err_str:
                    warnings.append(f"Comments disabled for YouTube video {vid}.")
                elif "quotaExceeded" in err_str or "dailyLimitExceeded" in err_str:
                    warnings.append("YouTube API quota exceeded.")
                    break
                else:
                    warnings.append(f"YouTube HTTP error on video {vid}: {he.resp.status}")
            except Exception as e:
                warnings.append(f"Error checking video {vid}: {str(e)}")

        if new_comments:
            db_manager.save_seen_comments(topic, new_comments)

        return new_comments, warnings
