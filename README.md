# AI Music Recommender

AI-powered music recommendation system built with Python using collaborative filtering and machine learning techniques.

## Overview

This project recommends artists to users based on their listening preferences and ratings.

The recommendation engine uses collaborative filtering and cosine similarity to identify users with similar tastes and suggest new artists they may enjoy.

## Features

* User-based collaborative filtering
* Artist recommendations
* Cosine similarity calculation
* FastAPI REST API
* Swagger documentation
* Automated tests with Pytest

## Project Structure

```text
ai-music-recommender/
│
├── api/
│   └── main.py
│
├── data/
│   └── raw/
│       └── user_artist_ratings.csv
│
├── notebooks/
│   └── 01-data-exploration.ipynb
│
├── src/
│   ├── data_loader.py
│   └── recommender.py
│
├── tests/
│   ├── test_recommender.py
│   └── test_api.py
│
├── requirements.txt
└── README.md
```

## Technologies

* Python
* Pandas
* Scikit-Learn
* FastAPI
* Pytest

## How to Run

### Clone the repository

```bash
git clone https://github.com/match-williansilva/ai-music-recommender.git
cd ai-music-recommender
```

### Create virtual environment

```bash
python -m venv .venv
```

### Activate virtual environment

Windows:

```bash
.venv\Scripts\activate
```

Git Bash:

```bash
source .venv/Scripts/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Run API

```bash
python -m uvicorn api.main:app --reload
```

API:

```text
http://127.0.0.1:8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

## Example Request

```http
GET /recommendations/1?top_n=3
```

## Example Response

```json
{
  "user_id": 1,
  "recommendations": [
    {
      "artist": "Simple Plan",
      "genre": "Punk Rock",
      "score": 4.26
    }
  ]
}
```

## Running Tests

```bash
python -m pytest
```

## Roadmap

* [x] Data loading
* [x] Exploratory analysis
* [x] Collaborative filtering
* [x] FastAPI integration
* [x] Automated tests
* [ ] Docker support
* [ ] Larger dataset
* [ ] TensorFlow recommendation model
* [ ] Recommendation explanations using LLMs

## Learning Goals

This project was developed as part of Applied AI Engineering studies, focusing on recommendation systems, machine learning fundamentals, API development, and software engineering best practices.
