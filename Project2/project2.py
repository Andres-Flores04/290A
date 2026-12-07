# %% [markdown]
# ## Scientific Question

# %% [markdown]
# How accurately can machine learning predict material band gaps from chemical and structural descriptors, and can a nonlinear neural network maintain its predictive performance when using a reduced set of important features?

# %% [markdown]
# ## Imports

# %%
import os
os.makedirs("figures", exist_ok=True)
os.makedirs("figures", exist_ok=True)
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_validate

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.preprocessing import StandardScaler

from sklearn.neural_network import MLPRegressor

from sklearn.inspection import permutation_importance

from sklearn.metrics import mean_squared_error, r2_score


# %% [markdown]
# ## Project Configuration Settings

# %%
RANDOM_STATE = 27
TEST_SIZE =0.20
CV_FOLDS = 5
FEATURE_CACHE = "data/features_1or2_stable.pkl"

# %%
# =============================
# Load Data
# =============================
def load_data():
    with open(FEATURE_CACHE, "rb") as f:
        data = pickle.load(f)
    
    X_df = data["X"]                          # Keep as DataFrame for column names
    X = X_df.values.astype(np.float32)
    y = data["y"]["band_gap"].values.astype(np.float32)
    
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    return X, y, X_df

# %%
X, y, X_df = load_data()

# %% [markdown]
# ## Preprocessing the Predictor Variables

# %%
X_df = X_df.dropna(axis=1, how="all")

# %% [markdown]
# ## Preprocessing the Target variable

# %%
pd.Series(y).describe()

# %%
# Visualization of my target band gaps
plt.hist(y, bins=30)
plt.xlabel("Band Gap")
plt.ylabel("Number of Materials")
plt.title("Distribution of Band Gaps")
plt.show()

# %%
print (np.sum(y==0))
print (np.mean(y==0) *100)


# %% [markdown]
# ## Baseline Linear Regression

# %%
# Splitting the Data
X_train, X_test, y_train, y_test = train_test_split(
    X_df,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

# %%
baseline = Pipeline([
    ("imputer", SimpleImputer(strategy='median')),
    ("model", LinearRegression())
])

# %% [markdown]
# ## 5-Fold Cross Validation

# %%
cv_results = cross_validate(
    baseline,
    X_train,
    y_train,
    cv=CV_FOLDS,
    scoring={
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }
)

# %%
cv_results

# %%
rmse_scores = -cv_results["test_RMSE"]
r2_scores = cv_results["test_R2"]


# %% [markdown]
# ## Initial Assessment of my Baseline Linear Model

# %%
print("Mean RMSE:", rmse_scores.mean())
print("Mean R^2:", r2_scores.mean())

# %% [markdown]
# ## Building the Neural Network

# %%
nn_model = Pipeline([
    ("imputer", SimpleImputer(strategy = "median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes = (64, 32),
        activation = "relu",
        max_iter = 1000,
        random_state= RANDOM_STATE
    ))
])

# %%
nn_model

# %%
cv_nn_results = cross_validate(
    nn_model, 
    X_train,
    y_train,
    cv=CV_FOLDS,
    scoring={
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
    },
    return_estimator =True
)

kf = KFold(n_splits= 5, shuffle =False)

importance_scores = []

# %%
rmse_nn_scores = -cv_nn_results["test_RMSE"]
r2_nn_scores = cv_nn_results["test_R2"]

# %%
print("Mean RMSE:", rmse_nn_scores.mean())
print("Mean R^2:", r2_nn_scores.mean())

# %% [markdown]
# ## Feature Importance

# %%
for fold, (train_idx, val_idx) in enumerate (kf.split(X_train)):
    model = cv_nn_results["estimator"][fold]

    X_val = X_train.iloc[val_idx]
    y_val = y_train[val_idx]

    result = permutation_importance(
        model, 
        X_val,
        y_val,
        scoring = "neg_root_mean_squared_error",
        n_repeats = 10, 
        random_state= RANDOM_STATE
)

    importance_scores.append(result.importances_mean)

# %%
mean_importance = np.mean(importance_scores, axis =0)

# %%
importance_df = pd.DataFrame({
    "Feature": X_train.columns, 
    "Importance": mean_importance
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending =False
)

# %%
importance_df.head(20)

# %% [markdown]
# ## Reduced Feature Models

# %%
top_10_features = importance_df.head(10)["Feature"].tolist()
top_20_features = importance_df.head(20)["Feature"].tolist()
top_40_features = importance_df.head(40)["Feature"].tolist()

# %%
X_train_10 = X_train[top_10_features]
X_train_20 = X_train[top_20_features]
X_train_40 = X_train[top_40_features]

# %%
nn_model_40 = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# %%
cv_nn_40_results = cross_validate(
    nn_model_40,
    X_train_40,
    y_train,
    cv=CV_FOLDS,
    scoring={
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }
)

# %%
nn_40_rmse = -cv_nn_40_results["test_RMSE"].mean()
nn_40_r2 = cv_nn_40_results["test_R2"].mean()

print("40-feature NN RMSE:", nn_40_rmse)
print("40-feature NN R²:", nn_40_r2)

# %%
nn_model_20 = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# %%
cv_nn_20_results = cross_validate(
    nn_model_20,
    X_train_20,
    y_train,
    cv=CV_FOLDS,
    scoring={
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }
)

# %%
nn_20_rmse = -cv_nn_20_results["test_RMSE"].mean()
nn_20_r2 = cv_nn_20_results["test_R2"].mean()

print("20-feature NN RMSE:", nn_20_rmse)
print("20-feature NN R²:", nn_20_r2)

# %%
nn_model_10 = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# %%
cv_nn_10_results = cross_validate(
    nn_model_10,
    X_train_10,
    y_train,
    cv=CV_FOLDS,
    scoring={
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }
)

# %%
nn_10_rmse = -cv_nn_10_results["test_RMSE"].mean()
nn_10_r2 = cv_nn_10_results["test_R2"].mean()

print("10-feature NN RMSE:", nn_10_rmse)
print("10-feature NN R²:", nn_10_r2)

# %%
cv_results_top40 = cross_validate(
    baseline,
    X_train_40,
    y_train,
    cv=CV_FOLDS,
    scoring={
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }
)

# %%
baseline_40_RMSE = -cv_results_top40["test_RMSE"].mean()
baseline_40_r2 = cv_results_top40["test_R2"].mean()

print("40-feature Baseline RMSE:", baseline_40_RMSE)
print("40-feature Baseline R²:", baseline_40_r2)

# %% [markdown]
# ## Hyperparameter Tuning

# %%
nn_model_40 = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        activation="relu",
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# %%
param_grid = {
    "model__hidden_layer_sizes": [
        (32,),
        (64,),
        (64, 32),
        (128, 64)
    ],
    "model__alpha": [
        0.0001,
        0.001,
        0.01
    ]
}

# %%
grid_search = GridSearchCV(
    nn_model_40, 
    param_grid, 
    cv=CV_FOLDS, 
    scoring ={
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"

    },
    refit="RMSE",
    n_jobs =-1
)

# %%
grid_search.fit(X_train_40, y_train)

# %%
print("Best parameters:", grid_search.best_params_)

# %%
best_idx = grid_search.best_index_

best_rmse = -grid_search.cv_results_["mean_test_RMSE"][best_idx]
best_r2 = grid_search.cv_results_["mean_test_R2"][best_idx]

print("Best RMSE:", best_rmse)
print("R²:", best_r2)

# %% [markdown]
# ## Uncertainty Estimation

# %%
seeds = [1, 78, 23, 6, 37]

models = []

for seed in seeds:
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=0.01,
            max_iter=1000,
            random_state=seed
        ))
    ])
    
    models.append(model)

# %%
for model in models: 
    model.fit(X_train_40, y_train)

# %%
predictions = []

for model in models: 
    predictions.append(model.predict(X_train_40))

# %%
predictions = np.array(predictions)
predictions.shape

# %%
mean_predictions = np.mean(predictions, axis=0)

# %%
mean_predictions.shape

# %%
uncertainty = np.std(predictions, axis=0)
uncertainty.shape

# %%
plt.hist(uncertainty, bins=30)
plt.xlabel("Prediction uncertainty (standard deviation)")
plt.ylabel("Number of materials")
plt.title("Distribution of Prediction Uncertainty")
plt.show()

# %%
errors = np.abs(mean_predictions - y_train)

# %%
plt.scatter(uncertainty, errors, alpha=0.3)
plt.xlabel("Prediction uncertainty (standard deviation)")
plt.ylabel("Absolute prediction error (eV)")
plt.title("Prediction Uncertainty vs. Prediction Error")
plt.show()

# %%
correlation = np.corrcoef(uncertainty, errors)[0, 1]
print(correlation)

# %% [markdown]
# ## Final Evaluation on the Held-out Test Set

# %%
final_full_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=0.0001,
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# %%
final_full_model.fit(X_train, y_train)

# %%
y_test_pred_full = final_full_model.predict(X_test)

# %%
test_rmse_full = np.sqrt(mean_squared_error(y_test, y_test_pred_full))
test_r2_full = r2_score(y_test, y_test_pred_full)

print("Full Model Test RMSE:", test_rmse_full)
print("Full Model Test R²:", test_r2_full)

# %%
X_test_40 = X_test[top_40_features]

# %%
final_reduced_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=0.01,
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# %%
final_reduced_model.fit(X_train_40, y_train)

# %%
y_test_pred_40 = final_reduced_model.predict(X_test_40)

# %%
test_rmse_40 = np.sqrt(mean_squared_error(y_test, y_test_pred_40))
test_r2_40 = r2_score(y_test, y_test_pred_40)

print("Reduced Model Test RMSE:", test_rmse_40)
print("Reduced Model Test R²:", test_r2_40)

# %%
# Final Linear Regression baseline
final_baseline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])

final_baseline.fit(X_train, y_train)

y_test_pred_baseline = final_baseline.predict(X_test)

test_rmse_baseline = np.sqrt(
    mean_squared_error(y_test, y_test_pred_baseline)
)

test_r2_baseline = r2_score(
    y_test,
    y_test_pred_baseline
)

print("Linear Regression Test RMSE:", test_rmse_baseline)
print("Linear Regression Test R²:", test_r2_baseline)

# %% [markdown]
# ## Graphs 

# %%

# Cross-validation results
models = ["Linear Regression", "Neural Network"]

rmse = [0.7608, 0.5089]
r2 = [0.5742, 0.8105]

# Create two side-by-side plots
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

# -------------------------
# RMSE
# -------------------------
ax[0].bar(models, rmse)

ax[0].set_ylabel("RMSE (eV)")
ax[0].set_title("Model Performance — RMSE")
ax[0].set_ylim(0, 0.85)

# Add values above bars
for i, value in enumerate(rmse):
    ax[0].text(
        i,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

# -------------------------
# R²
# -------------------------
ax[1].bar(models, r2)

ax[1].set_ylabel("R²")
ax[1].set_title("Model Performance — R²")
ax[1].set_ylim(0, 0.9)

# Add values above bars
for i, value in enumerate(r2):
    ax[1].text(
        i,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

# Overall figure title
fig.suptitle(
    "Neural Network Outperformed the Linear Baseline",
    fontsize=14
)

# Improve spacing
plt.tight_layout()

fig.savefig("Figures/model_performance_cv.png", dpi=300)
plt.show()

# %%
features = [141, 40, 20, 10]

rmse = [
    0.5089,
    0.5265,
    0.5768,
    0.6938
]

plt.figure(figsize=(7, 5))

plt.plot(features, rmse, marker="o")

plt.xlabel("Number of Features")
plt.ylabel("Cross-Validation RMSE (eV)")
plt.title("Neural Network Performance vs. Number of Features")

plt.gca().invert_xaxis()

plt.tight_layout()

plt.savefig("figures/feature_reduction.png", dpi=300)
plt.show()

# %%
top_features = importance_df.head(15).sort_values(
    "Importance"
)

plt.figure(figsize=(8, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Permutation Importance")
plt.ylabel("Feature")
plt.title("Top 15 Features by Permutation Importance")

plt.tight_layout()
plt.savefig("figures/top15_features.png", dpi=300)
plt.show()

# %%
plt.figure(figsize=(7, 5))

plt.scatter(
    uncertainty,
    errors,
    alpha=0.4
)

plt.xlabel("Prediction Uncertainty")
plt.ylabel("Absolute Prediction Error")
plt.title("Prediction Uncertainty vs. Absolute Error")

plt.text(
    0.95,
    0.95,
    f"Correlation = {correlation:.3f}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top"
)

plt.tight_layout()
plt.savefig("figures/uncertainty_vs_error.png", dpi=300)
plt.show()

# %%
models = [
    "Linear Regression (141)",
    "Full NN (141)",
    "Reduced NN (40)"
    ]

test_rmse = [0.6669, 0.4173, 0.4010]
test_r2 = [0.5770, 0.8344, 0.8471]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

# RMSE
ax[0].bar(models, test_rmse)
ax[0].set_ylabel("Test RMSE (eV)")
ax[0].set_title("Final Test RMSE")

# R²
ax[1].bar(models, test_r2)
ax[1].set_ylabel("Test R²")
ax[1].set_title("Final Test R²")

plt.tight_layout()
plt.savefig("figures/final_test_performance.png", dpi=300)
plt.show()

# %%
# %% [markdown]
# ## Saving Results

# %%
results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Full NN",
        "Reduced NN"
    ],
    "Features": [
        141,
        141,
        40
    ],
    "Test_RMSE": [
        test_rmse_baseline,
        test_rmse_full,
        test_rmse_40
    ],
    "Test_R2": [
        test_r2_baseline,
        test_r2_full,
        test_r2_40
    ]
})

results.to_csv(
    "results/model_results.csv",
    index=False
)

# %%
cv_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Neural Network"
    ],
    "Features": [
        141,
        141
    ],
    "CV_RMSE": [
        0.7608,
        0.5089
    ],
    "CV_R2": [
        0.5742,
        0.8105
    ]
})

cv_results.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

# %%
feature_reduction_results = pd.DataFrame({
    "Features": [
        141,
        40,
        20,
        10
    ],
    "CV_RMSE": [
        0.5089,
        0.5265,
        0.5768,
        0.6938
    ]
})

feature_reduction_results.to_csv(
    "results/feature_reduction_results.csv",
    index=False
)


