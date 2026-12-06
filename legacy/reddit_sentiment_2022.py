"""Historical VADER collection method; retrospective search is not a pre-event snapshot."""
import os
import time
import statistics
import praw
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def main():
    reddit = praw.Reddit(
        client_id=os.environ["REDDIT_CLIENT_ID"],
        client_secret=os.environ["REDDIT_CLIENT_SECRET"],
        user_agent=os.environ["REDDIT_USER_AGENT"]
    )
    countries = [
        "Ukraine", "United Kingdom", "Spain", "Sweden", "Serbia", "Italy",
        "Moldova", "Greece", "Portugal", "Norway", "Netherlands", "Poland",
        "Estonia", "Lithuania", "Australia", "Azerbaijan", "Switzerland",
        "Romania", "Belgium", "Armenia", "Finland", "Czechia", "Iceland",
        "France", "Germany"
    ]
    analyzer = SentimentIntensityAnalyzer()
    sentiment_data = []
    for country in countries:
        scores = []
        try:
            for submission in reddit.subreddit("eurovision").search(f"{country} Eurovision 2022", sort="top", time_filter="year", limit=3):
                submission.comments.replace_more(limit=0)
                for comment in submission.comments.list():
                    body = comment.body.strip()
                    if len(body) < 10 or country.lower() not in body.lower():
                        continue
                    scores.append(analyzer.polarity_scores(body)["compound"])
                    if len(scores) >= 100:
                        break
                if len(scores) >= 100:
                    break
        except Exception as exc:
            print(f"Collection failed for {country}: {type(exc).__name__}")
        normalized = (statistics.mean(scores)+1)/2 if scores else 0.5
        sentiment_data.append({"Country":country,"SentimentScore":round(normalized,4),"NumComments":len(scores)})
        time.sleep(2)
    pd.DataFrame(sentiment_data).to_csv("reddit_sentiment_scores_2022.csv",index=False)

if __name__ == "__main__":
    main()
