import numpy as np
from numpy.linalg import norm

# 1) Ratings Matrix
    #Rows = Users (U1 → U4)
    #Columns = Songs (A → F)
ratings_matrix = np.array([
    [5, 4, 3, 0, 4, 2],   # User 1
    [4, 2, 5, 3, 0, 4],   # User 2
    [3, 5, 4, 4, 3, 0],   # User 3
    [0, 3, 4, 5, 4, 4],   # User 4
], dtype=float)

user_names = ["User1", "User2", "User3", "User4"]
item_names = ["A", "B", "C", "D", "E", "F"]


# 2) Compute cosine similarity between each pair of users
def compute_similarity(ratings):
    #take the first number of the shape, which is 4 the number of users
    num_users = ratings.shape[0]
    
    # Create an empty table for similarities, and we will fill it as we compute them.
    similarity = np.zeros((num_users, num_users)) 

    for user_a in range(num_users):
        for user_b in range(num_users):

            if user_a == user_b:
                similarity[user_a, user_b] = 1.0  # identical to self
                continue

            vec_a = ratings[user_a] 
            vec_b = ratings[user_b]

            dot = np.dot(vec_a, vec_b) #ru​⋅rv​
            length = norm(vec_a) * norm(vec_b) #∣∣ru​∣∣⋅∣∣rv​∣∣

            if length == 0:
                similarity[user_a, user_b] = 0
            else:
                similarity[user_a, user_b] = dot / length #sim(u,v)=ru​⋅rv ​/ ∣∣ru​∣∣⋅∣∣rv​∣∣

    return similarity

# 3) Weighted Average Formula to predict missing ratings
def predict_missing(ratings, similarity):
    num_users, num_items = ratings.shape #4 users, 6 items.
    # Make a copy of the ratings matrix to fill the missing values into this copy.
    filled_matrix = ratings.copy() 
    prediction_list = []

    #Loop over every user and every song.
    # Iterate over each user
    for user in range(num_users):
        # Iterate over each item(songs)
        for item in range(num_items):

            # skip items that already have ratings
            # We only want to predict for zeros (missing ratings).
            if ratings[user, item] != 0:
                continue

            # find users who rated this item
            neighbors = []
            for other_user in range(num_users):
                # don’t use the same user as a neighbor and has rated the item
                if other_user != user and ratings[other_user, item] != 0:
                    neighbors.append(other_user)

            # If no one else rated this item, we cannot predict it.
            if len(neighbors) == 0:
                continue

            # similarities + ratings of neighbors
            neighbor_sims = np.array([similarity[user, n] for n in neighbors]) # sim(u,v)
            neighbor_ratings = np.array([ratings[n, item] for n in neighbors])# R(v,i)

            numerator = np.sum(neighbor_sims * neighbor_ratings)# Σ sim(u,v) * R_v,i
            denominator = np.sum(np.abs(neighbor_sims))    # Σ |sim(u,v)|  (sum of absolute similarities)

            if denominator == 0:
                continue

            predicted_value = numerator / denominator
            confidence = denominator   # confidence = sum of similarities

            filled_matrix[user, item] = predicted_value
            prediction_list.append((user, item, predicted_value, confidence)) 

    return filled_matrix, prediction_list


# 4) Run and print results
if __name__ == "__main__":
    print("Original Ratings Matrix:")
    print(ratings_matrix)
    print()

    similarity_matrix = compute_similarity(ratings_matrix)
    print("User Similarity Matrix (rounded):")
    print(np.round(similarity_matrix, 4))
    print()

    completed, predictions = predict_missing(ratings_matrix, similarity_matrix)

    print("Predicted Missing Ratings:")
    for user, item, pred, conf in predictions:
        print(f"{user_names[user]} on {item_names[item]}: "
              f"predicted = {pred:.4f}, confidence = {conf:.4f}")
    print()

    print("Completed Ratings Matrix:")
    print(np.round(completed, 2))
