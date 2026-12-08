# Movie Recommendation System

## Project Overview

This project focuses on building a movie recommendation system using the MovieLens Latest Small dataset.

The goal is to recommend movies based on movie content and user rating patterns.

I explored different recommendation techniques, compared their performance, and developed a Streamlit application that recommends movies based on their genres and tags.

## Dataset

The project uses the MovieLens Latest Small dataset.

It contains four files:

- `movies.csv`: Movie IDs, titles, and genres.
- `ratings.csv`: User ratings for movies.
- `tags.csv`: Tags added by users to describe movies.
- `links.csv`: Movie IDs linked to IMDb and TMDb IDs.

Dataset overview:

- 9,742 movies
- 100,836 ratings
- 610 users
- 3,683 tags

The dataset can be obtained from [MovieLens](https://grouplens.org/datasets/movielens/).

## Project Workflow

1. **Exploratory Data Analysis:** Explored movie genres, rating distributions, popular movies, average ratings, and user-generated tags.
2. **Data Preparation:** Cleaned tags, grouped tags by movie, and combined genres and tags.
3. **Content-Based Filtering:** Used TF-IDF and cosine similarity to recommend movies with similar content.
4. **Weighted Content-Based Filtering:** Repeated tag text to give tags more influence in the TF-IDF representation.
5. **User-Based Collaborative Filtering:** Used similarities between users and their rating patterns to recommend movies.
6. **Improved Collaborative Filtering:** Applied mean-centering and similarity-weighted rating deviations.
7. **SVD:** Used matrix factorization to predict user ratings.
8. **Evaluation:** Compared recommendation quality using Precision@10 and Recall@10, and rating prediction errors using RMSE and MAE.
9. **Application:** Developed a Streamlit application for movie recommendations with posters from TMDb.

## Model Evaluation

| Model | Precision@10 | Recall@10 |
|---|---:|---:|
| Content-Based Filtering | 0.00501 | 0.00710 |
| Weighted Content-Based Filtering | 0.00501 | 0.00710 |
|  Collaborative Filtering | 0.03528 | 0.03709 |
| SVD | 0.04708 | 0.03674 |

SVD achieved the highest Precision@10, while Improved Collaborative Filtering achieved the highest Recall@10.

SVD rating prediction results:

- RMSE: 0.8831
- MAE: 0.6749

## Streamlit Application

The application allows users to:

- Select a movie.
- Choose the number of recommendations.
- View similar movie recommendations.
- See movie genres and similarity scores.
- View movie posters when available.

The app uses Content-Based Filtering with TF-IDF and cosine similarity.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Movie-Recommendation-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the MovieLens CSV files inside:

```text
data/movielens/
```

### 5. Configure TMDb API key

Create `.streamlit/secrets.toml` and add:

```toml
TMDB_API_KEY = "your_actual_api_key"
```

Keep this file private. Do not upload it to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Scikit-Surprise
- Streamlit
- TMDb API

## Author

**Sarita Puri**  
