import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("anime.csv")

# Keep only useful columns
df = df[["name", "genre", "type", "rating", "members"]]

# Clean data
df["genre"] = df["genre"].fillna("")
df["type"] = df["type"].fillna("")

# Create combined text feature
df["tags"] = df["genre"] + " " + df["type"]

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["tags"])

# Compute similarity
similarity = cosine_similarity(tfidf_matrix)

# Recommendation function
def recommend(anime_name, top_n=10):
    if anime_name not in df["name"].values:
        print("❌ Anime not found in database.")
        return

    idx = df[df["name"] == anime_name].index[0]

    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\n🔥 Because you liked: {anime_name}")
    print("👉 You may also like:\n")

    shown = 0
    for i in scores[1:]:
        anime = df.iloc[i[0]]
        print(f"✅ {anime['name']}  | ⭐ {anime['rating']}  | 👥 {anime['members']}")
        shown += 1
        if shown >= top_n:
            break

# Show total anime
print("🎌 Total anime in database:", len(df))

# Run
choice = input("Enter anime name: ")
recommend(choice)
