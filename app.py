
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests

st.set_page_config(
    page_title="MOVIES",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #141414;
    color: white;
}

.block-container {
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(90deg, #500000, #222222);
    padding: 35px;
    border-radius: 12px;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #dddddd;
    font-size: 17px;
}

.movie-card {
    background-color: #252525;
    padding: 20px;
    border-radius: 10px;
    border: 1px solid #383838;
    margin-bottom: 15px;
    min-height: 150px;
}

.movie-card h3 {
    color: white;
    font-size: 19px;
}

.movie-card p {
    color: #cccccc;
}

.score {
    color: #ff4545;
    font-weight: bold;
}

.stButton > button {
    background-color: #e50914;
    color: white;
    border: none;
    border-radius: 6px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #b20710;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Load datasets
@st.cache_data
def load_data():
    movies = pd.read_csv("data/movielens/movies.csv")
    tags = pd.read_csv("data/movielens/tags.csv")
    links = pd.read_csv("data/movielens/links.csv")

    tags["tag"] = tags["tag"].str.strip().str.lower()
    tags = tags[tags["tag"] != "in netflix queue"]

    tags_by_movie = (
        tags.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x))
        .reset_index()
    )

    content_data = movies.merge(
        tags_by_movie,
        on="movieId",
        how="left"
    )

    content_data["tag"] = content_data["tag"].fillna("")

    content_data["genres"] = content_data["genres"].str.replace(
        "|", " ", regex=False
    )

    # Give tags more influence
    content_data["content"] = (
        content_data["genres"] + " " +
        content_data["tag"] + " " +
        content_data["tag"]
    )

    content_data = content_data.merge(
        links[["movieId", "tmdbId"]],
        on="movieId",
        how="left"
    )

    return content_data


# Get movie posters from TMDb
@st.cache_data
def get_movie_poster(tmdb_id):

    if pd.isna(tmdb_id):
        return None

    api_key = st.secrets["TMDB_API_KEY"]

    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

    try:
        response = requests.get(
            url,
            params={"api_key": api_key},
            timeout=10
        )

        if response.status_code == 200:
            poster_path = response.json().get("poster_path")

            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"

        else:
            print("TMDb status code:", response.status_code)

    except requests.RequestException as error:
        print(f"TMDb error: {error}")

    return None


# Build TF-IDF model
@st.cache_resource
def build_model():
    tfidf = TfidfVectorizer(stop_words="english")

    tfidf_matrix = tfidf.fit_transform(
        content_data["content"]
    )

    return tfidf_matrix


content_data = load_data()
tfidf_matrix = build_model()


# Movie recommendation function
def recommend_movies(movie_title, top_n=10):

    movie_index = content_data[
        content_data["title"] == movie_title
    ].index[0]

    scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_indices = scores.argsort()[::-1]

    similar_indices = [
        i for i in similar_indices if i != movie_index
    ][:top_n]

    recommendations = content_data.iloc[similar_indices][
        ["title", "genres", "tmdbId"]
    ].copy()

    recommendations["similarity_score"] = scores[similar_indices]

    return recommendations


#  heading
st.markdown("""
<div class="hero">
    <h1>🎬 Movies</h1>
    <p>Find movies you'll love, based on the movies you enjoy.</p>
</div>
""", unsafe_allow_html=True)


# Movie selection
st.subheader("Find Your Next Favourite Movie")

col1, col2 = st.columns([3, 1])

with col1:
    movie_list = sorted(content_data["title"].unique())

    selected_movie = st.selectbox(
        "Select a movie",
        movie_list
    )

with col2:
    number_of_movies = st.selectbox(
        "Number of movies",
        [5, 10, 15, 20],
        index=1
    )


if st.button("Recommend Movies", use_container_width=True):

    recommendations = recommend_movies(
        selected_movie,
        number_of_movies
    )

    st.subheader("Recommended For You")
    st.write(f"Because you selected **{selected_movie}**")

    # Display movies 
    for start in range(0, len(recommendations), 2):

        col1, col2 = st.columns(2)
        columns = [col1, col2]

        for column, (_, movie) in zip(
            columns,
            recommendations.iloc[start:start + 2].iterrows()
        ):

            with column:
                poster = get_movie_poster(movie["tmdbId"])

                if poster:
                    st.image(poster, width=180)
                else:
                    st.write("Poster unavailable")

                st.markdown(f"""
                <div class="movie-card">
                    <h3>{movie['title']}</h3>
                    <p><b>Genres:</b> {movie['genres']}</p>
                    <p class="score">
                        Similarity: {movie['similarity_score']:.2%}
                    </p>
                </div>
                """, unsafe_allow_html=True)


# Footer
st.divider()

st.markdown(
    "<p style='text-align:center;color:#888;'>"
    "Movies | Movie Recommendation System"
    "</p>",
    unsafe_allow_html=True
)
