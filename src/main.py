from fastapi import FastAPI, HTTPException

from src.recommender import recommend_artists

app = FastAPI(
    title="AI Music Recommender",
    description="Music recommendation API using collaborative filtering.",
    version="0.1.0"
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int, top_n: int = 5):
    try:
        recommendations = recommend_artists(user_id=user_id, top_n=top_n)

        return {
            "user_id": user_id,
            "top_n": top_n,
            "recommendations": recommendations
        }
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))