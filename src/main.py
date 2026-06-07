from src.evaluation import evaluate_user

score = evaluate_user(
    user_id=1,
    relevant_artists=[
        "Simple Plan",
        "The Offspring"
    ],
    k=3
)

print(f"Precision@3: {score:.2f}")