import rp_main
#from rp_main import iris_sample, iris_targ, mnist_sample
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.model_selection import StratifiedKFold, cross_val_score

mnist_data_manual = rp_main.mnist_calc.random_projection_funct(rp_main.mnist_sample, target_dim=rp_main.target_dim_mnist,
                                                               random_state=rp_main.rand_state)
iris_data_manual = rp_main.iris_calc.random_projection_funct(rp_main.iris_sample, target_dim=rp_main.target_dim_iris,
                                             random_state=rp_main.rand_state)
while True:
    print("Choose the dataset: ")
    print("[1] Iris")
    print("[2] MNIST")
    usr = input("Your choice: ")
    match usr:
        case '1':
            #making X a clean 2D array
            X = np.atleast_2d(np.asarray(iris_data_manual, dtype=np.float64))   #number of samples
            d = X.shape[1]      #number of columns (features)
            y = np.asarray(rp_main.iris_targ)
            Z = rp_main.random_projection.GaussianRandomProjection(
                n_components=d,
                random_state=rp_main.rand_state,
            ).fit_transform(rp_main.iris_sample)
            break
        case '2':
            X = np.atleast_2d(np.asarray(mnist_data_manual, dtype=np.float64))
            y = np.asarray(rp_main.mnist_targ).ravel()
            d = X.shape[1]

            if X.shape[0] != y.shape[0]:        #if there's a mismatch
                if X.shape[1] == y.shape[0]:    #if features (cols) and samples (rows) are stored sideways
                    X = X.T
                elif X.shape[0] < y.shape[0]:   #cut off extra data from y if X has fewer rows
                                                #(X, as the custom one, is the lead in here)
                    y = y[: X.shape[0]]
                else:
                    raise ValueError(f"Cannot align X with shape {X.shape} to y with {y.shape[0]} samples.")

            Z = rp_main.random_projection.GaussianRandomProjection(
                n_components=d,
                random_state=rp_main.rand_state,
            ).fit_transform(rp_main.mnist_sample)
            break
        case _:
            print("Invalid choice, try 1 or 2 next time")
            continue    #"You missed that one, TRY ANOTHER!"

k = 5   #number of neighbours
knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)

#1. Cross value k-NN accuracy
#measure the performance by dividing dataset into N subsets of equal size (fold), train the model on N-1
#of those subsets & test on the last fold. Repeat N times till each fold is used as a test once.
#it measures whether custom-made vectors achieve similar classification accuracy to library on unseen data
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)     #allows for maintaining the distribution
acc_x = cross_val_score(knn, X, y, cv=cv, scoring="accuracy")
acc_z = cross_val_score(knn, Z, y, cv=cv, scoring="accuracy")
print(f"Custom RP 5-fold CV accuracy: {acc_x.mean():.5f} +/- {acc_x.std():.5f}")
print(f"GaussianRP 5-fold CV accuracy: {acc_z.mean():.5f} +/- {acc_z.std():.5f}")

#2. Top-k neighbor overlap between vector sets X and Z
#for every sample 'i' find k closest neighbours in X and Z (drop i via [:,1:]),
#then calculate the fraction of those 5 neighbours that appear in both sets
#it's to check how those codes group vectors innto local neighbourhoods
nn_x = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X)
nn_z = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(Z)

nbrs_x = nn_x.kneighbors(X, return_distance=False)[:, 1:]
nbrs_z = nn_z.kneighbors(Z, return_distance=False)[:, 1:]

overlaps = [len(set(a) & set(b)) / k for a, b in zip(nbrs_x, nbrs_z)]
print(f"Mean top-{k} neighbor overlap (X vs Z): {np.mean(overlaps):.4f}")

#3. Same-fold k-NN prediction & probability agreement on X vs Z
pred_x = np.empty_like(y)
pred_z = np.empty_like(y)
proba_x = np.zeros((len(y), len(np.unique(y))), dtype=np.float64)
proba_z = np.zeros((len(y), len(np.unique(y))), dtype=np.float64)

for train_idx, test_idx in cv.split(X, y):
    m_x = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(X[train_idx], y[train_idx])
    m_z = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(Z[train_idx], y[train_idx])
    pred_x[test_idx] = m_x.predict(X[test_idx])         #predict the winning class label and save it
    pred_z[test_idx] = m_z.predict(Z[test_idx])
    proba_x[test_idx] = m_x.predict_proba(X[test_idx])  #get estimated probability of neighbouts match
    proba_z[test_idx] = m_z.predict_proba(Z[test_idx])

pred_agreement = np.mean(pred_x == pred_z)      #how many samples do both methods share (more means better)
mae_proba = np.mean(np.abs(proba_x - proba_z))  #average absoulte differennce between the models (less means better)
print(f"Out-of-fold k-NN predicted class agreement (X vs Z): {pred_agreement:.4f}")
print(f"Out-of-fold k-NN class probability MAE (X vs Z): {mae_proba:.4f}")  #the tested-on data is out of the fold while
                                                                            #training, so the kNN wont just read the ans
                                                                            #while predicting