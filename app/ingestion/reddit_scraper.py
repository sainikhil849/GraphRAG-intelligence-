import os
import time
from datetime import datetime, timezone
from dotenv import load_dotenv
import praw

load_dotenv()

SUBREDDITS = ["LocalLLaMA", "MachineLearning", "ArtificialIntelligence", "OpenAI"]
POSTS_PER_SUB = 50
MAX_COMMENTS_PER_POST = 20


def get_quarter(dt: datetime) -> str:
    q = (dt.month - 1) // 3 + 1
    return f"Q{q} {dt.year}"


def ts_to_meta(unix_ts: float) -> dict:
    dt = datetime.fromtimestamp(unix_ts, tz=timezone.utc)
    return {
        "timestamp": int(unix_ts),
        "created_at": dt.isoformat(),
        "year": dt.year,
        "month": dt.month,
        "quarter": get_quarter(dt),
    }


def get_reddit_client() -> praw.Reddit:
    return praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT"),
    )


def scrape_reddit(limit_per_sub: int = POSTS_PER_SUB) -> list[dict]:
    reddit = get_reddit_client()
    all_data = []

    for sub_name in SUBREDDITS:
        print(f"Scraping r/{sub_name}...")
        subreddit = reddit.subreddit(sub_name)
        for post in subreddit.hot(limit=limit_per_sub):
            if post.stickied:
                continue
            meta = ts_to_meta(post.created_utc)
            post_data = {
                "type": "post",
                "id": post.id,
                "title": post.title or "",
                "body": post.selftext or "",
                "author": str(post.author) if post.author else "[deleted]",
                "subreddit": sub_name,
                "source": "reddit",
                "score": post.score,
                "url": post.url,
                **meta,
            }
            all_data.append(post_data)

            post.comments.replace_more(limit=0)
            for comment in post.comments.list()[:MAX_COMMENTS_PER_POST]:
                if not getattr(comment, "body", None):
                    continue
                if comment.body in ["[deleted]", "[removed]"]:
                    continue
                c_meta = ts_to_meta(comment.created_utc)
                comment_data = {
                    "type": "comment",
                    "id": comment.id,
                    "body": comment.body,
                    "author": str(comment.author) if comment.author else "[deleted]",
                    "subreddit": sub_name,
                    "source": "reddit",
                    "parent_id": post.id,
                    "score": comment.score,
                    **c_meta,
                }
                all_data.append(comment_data)

            time.sleep(0.5)

    print(f"Total items scraped: {len(all_data)}")
    return all_data


if __name__ == "__main__":
    data = scrape_reddit(limit_per_sub=10)
    print(data[:2])
