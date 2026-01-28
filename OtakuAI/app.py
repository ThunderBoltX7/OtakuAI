from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load and prepare data
df = pd.read_csv("anime.csv")
df = df[["name", "genre", "type", "rating", "members"]]
df["genre"] = df["genre"].fillna("")
df["type"] = df["type"].fillna("")
df["tags"] = df["genre"] + " " + df["type"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["tags"])
similarity = cosine_similarity(tfidf_matrix)

# Recommendation function
def recommend(anime_name, top_n=10):
    if anime_name not in df["name"].values:
        return ["Anime not found in database."]
    idx = df[df["name"] == anime_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    recommendations = []
    count = 0
    for i in scores[1:]:
        anime = df.iloc[i[0]]
        recommendations.append(f"{anime['name']} | ⭐ {anime['rating']} | 👥 {anime['members']}")
        count += 1
        if count >= top_n:
            break
    return recommendations

# Routes
@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None
    anime_name = ""
    if request.method == "POST":
        anime_name = request.form.get("anime_name")
        recommendations = recommend(anime_name)
    return render_template("index.html", recommendations=recommendations, anime_name=anime_name)

if __name__ == "__main__":
    app.run(debug=True)
