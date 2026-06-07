from src.evaluation import train_test_split

train_df, test_df = train_test_split()

print("Train:", len(train_df))
print("Test:", len(test_df))