from src.recommender import recommend_artists

recommendations = recommend_artists(user_id=1, top_n=5)

for recommendation in recommendations:
    print(recommendation)