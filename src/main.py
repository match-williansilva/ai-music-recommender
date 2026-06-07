from src.evaluation import evaluate_all_users_holdout

score = evaluate_all_users_holdout(k=3)

print(f"Average Holdout Precision@3: {score:.4f}")