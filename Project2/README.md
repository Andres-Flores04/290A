# Predicting Material Band Gaps Using Machine Learning

**Author:** Jesus Andres Flores  
**Course:** AI SCI 290A — Project 2

**Video:** [Project Video Summary]([text](https://youtu.be/qOtzxOv_vwQ))

## The Question

Can machine learning accurately predict material band gaps using fewer features?

A material's band gap is an important electronic property that helps determine whether a material behaves as a conductor, semiconductor, or insulator. Accurately predicting band gaps can assist in identifying materials for applications in electronics, solar energy, and other technologies.

This project investigates whether a neural network can outperform a traditional linear regression model when predicting material band gaps and whether comparable predictive performance can be maintained using a reduced number of chemical and structural features.

### Dataset

The dataset was obtained from the Materials Project database and contains stable materials composed of one or two chemical elements. Chemical and structural descriptors were generated using the matminer Python library.

| Dataset Property | Value |
|---|---:|
| Total materials | 5,141 |
| Original features | 263 |
| Features after preprocessing | 141 |
| Training observations | 4,112 |
| Testing observations | 1,029 |
| Materials with zero band gap | 3,994 |
| Target variable | Band gap (eV) |

## Results

### 1. Data Preprocessing and Modeling Approach

Of the original 263 features, 122 were removed because they consisted entirely of missing values. The remaining missing values were handled using median imputation.

The dataset was divided into an 80% training set and a 20% testing set. Five-fold cross-validation was performed on the training data to evaluate model performance.

Two initial models were developed:

- **Linear Regression:** A baseline model used to evaluate linear relationships between material descriptors and band gaps.
- **Neural Network:** A multilayer perceptron regressor with two hidden layers containing 64 and 32 neurons, respectively, using the ReLU activation function.

Standardization was applied to the neural network's predictors. Preprocessing was incorporated into scikit-learn pipelines to prevent information leakage during cross-validation.

Model performance was evaluated using Root Mean Squared Error (RMSE) and the coefficient of determination (R²).

### 2. Initial Model Performance

Both models were initially evaluated using all 141 available features.

| Model | Features | CV RMSE (eV) | CV R² |
|---|---:|---:|---:|
| Linear Regression | 141 | 0.7608 | 0.5742 |
| Neural Network | 141 | 0.5089 | 0.8105 |

![Initial Model Performance](figures/model_performance_cv.png)

The neural network achieved a lower RMSE and higher R² than the linear regression baseline. This suggests that the neural network was better able to capture complex relationships between material descriptors and band gaps.

### 3. Feature Importance and Reduction

Permutation importance was used to identify the features that contributed most strongly to the neural network's predictive performance.

Feature importance was calculated using the validation data from each of the five cross-validation folds and averaged across the folds.

![Feature Importance](figures/top15_features.png)

After ranking the features, additional neural networks were trained using the 40, 20, and 10 most important features.

| Model | Features | CV RMSE (eV) | CV R² |
|---|---:|---:|---:|
| Full Neural Network | 141 | 0.5089 | 0.8105 |
| Reduced Neural Network | 40 | 0.5265 | 0.7968 |
| Reduced Neural Network | 20 | 0.5768 | 0.7588 |
| Reduced Neural Network | 10 | 0.6938 | 0.6494 |
| Reduced Linear Regression | 40 | 0.7793 | 0.5517 |

![Feature Reduction](figures/feature_reduction.png)

The 40-feature neural network maintained performance comparable to the full neural network while using approximately 72% fewer features.

Further reducing the number of features to 20 or 10 resulted in a greater decline in predictive performance. Therefore, the 40-feature neural network was selected for further optimization.

### 4. Hyperparameter Tuning

GridSearchCV was used to optimize the architecture and regularization strength of the 40-feature neural network.

The following hyperparameters were evaluated:

| Hyperparameter | Values Tested |
|---|---|
| Hidden layer sizes | (32,), (64,), (64, 32), (128, 64) |
| Alpha | 0.0001, 0.001, 0.01 |
| Cross-validation folds | 5 |

The optimal hyperparameters were:

| Hyperparameter | Optimal Value |
|---|---|
| Hidden layer sizes | (128, 64) |
| Alpha | 0.01 |

The optimized model achieved the following cross-validation results:

| Metric | Value |
|---|---:|
| RMSE (eV) | 0.4993 |
| R² | 0.8180 |

Hyperparameter tuning improved the predictive performance of the reduced neural network, allowing it to outperform the original full neural network during cross-validation.

### 5. Uncertainty Estimation

An ensemble of five neural networks was trained using the optimized hyperparameters and different random seeds.

The standard deviation of the ensemble predictions was used as an estimate of model uncertainty. This uncertainty estimate was compared against the absolute prediction error on the training dataset.

![Uncertainty vs. Prediction Error](figures/uncertainty_vs_error.png)

The correlation between estimated uncertainty and absolute prediction error was approximately 0.409.

This indicates a moderate positive relationship between model uncertainty and prediction error. Materials with greater disagreement between neural network predictions tended to have larger prediction errors.

However, this method provides an estimate of model disagreement rather than a calibrated measure of predictive uncertainty.

### 6. Final Test Results

The final models were evaluated using the held-out testing dataset, which was not used during model development.

| Model | Features | Test RMSE (eV) | Test R² |
|---|---:|---:|---:|
| Linear Regression | 141 | 0.6669 | 0.5770 |
| Full Neural Network | 141 | 0.4173 | 0.8344 |
| Tuned Reduced Neural Network | 40 | 0.4010 | 0.8471 |

![Final Test Performance](figures/final_test_performance.png)

The optimized 40-feature neural network achieved the lowest test RMSE and highest test R² of the three models.

Compared with the full neural network, the optimized reduced model achieved:

- Approximately 71.6% fewer input features.
- Approximately 3.9% lower test RMSE.
- An improvement in test R² from 0.8344 to 0.8471.

These results demonstrate that competitive predictive performance can be achieved using a substantially smaller set of material descriptors.

### 7. Conclusion and Limitations

The results demonstrate that machine learning can predict material band gaps while substantially reducing the number of input features.

The neural network consistently outperformed the linear regression baseline. Through permutation importance, feature reduction, and hyperparameter tuning, a neural network using only 40 features achieved the strongest performance on the held-out testing dataset.

However, several limitations should be considered:

- The dataset was restricted to stable materials containing only one or two elements.
- Approximately 77.7% of the materials had a band gap of zero, potentially influencing overall model performance.
- Feature selection was not performed using fully nested cross-validation.
- Uncertainty estimates were evaluated on training observations rather than independent testing observations.
- The reduced neural network also underwent hyperparameter tuning, meaning its improved performance cannot be attributed solely to feature reduction.

Future work could investigate more chemically complex materials, evaluate performance separately for materials with nonzero band gaps, and explore additional uncertainty estimation methods.

## How to Run It

### Environment Setup

Create the Conda environment using the provided environment file:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate project2
```

The project was developed using Python 3.10.22.

### Getting the Data

The dataset is obtained from the Materials Project API and processed using matminer.

1. Create a Materials Project account and obtain an API key from https://materialsproject.org/.

2. Set the API key as an environment variable:

```bash
export PMG_MAPI_KEY="YOUR_API_KEY"
```

3. Download the data and generate the material descriptors:

```bash
python fetchdata.py
```

The script automatically creates the `data/` directory and generates the following files:

- `data/summaries_1or2_stable.pkl`
- `data/features_1or2_stable.pkl`

These files are excluded from the GitHub repository.

Because the Materials Project database is periodically updated, newly downloaded datasets may differ from the dataset originally used in this project.

### Running the Analysis

Once the dataset has been generated, run the following command from the project directory:

```bash
python project2.py
```

The script automatically performs:

- Data preprocessing
- Linear regression baseline modeling
- Neural network modeling
- Five-fold cross-validation
- Permutation feature importance
- Feature reduction
- Hyperparameter tuning
- Uncertainty estimation
- Final test evaluation

All generated figures and numerical results are saved in the `figures/` and `results/` directories, respectively.

## Contents

| File or Directory | Description |
|---|---|
| `README.md` | Project documentation, methodology, and results |
| `project2.py` | Complete machine learning analysis |
| `fetchdata.py` | Materials Project data acquisition and feature generation |
| `environment.yml` | Conda environment and required dependencies |
| `.gitignore` | Files and directories excluded from Git |
| `data/` | Locally generated datasets |
| `figures/` | Figures generated during the analysis |
| `results/` | Numerical results saved as CSV files |

### Figures

| File | Description |
|---|---|
| `model_performance_cv.png` | Initial model performance comparison |
| `top15_features.png` | Top 15 features ranked by permutation importance |
| `feature_reduction.png` | Model performance across different feature counts |
| `uncertainty_vs_error.png` | Relationship between estimated uncertainty and prediction error |
| `final_test_performance.png` | Final model performance on the testing dataset |

### Results

| File | Description |
|---|---|
| `model_results.csv` | Final model evaluation results |
| `cross_validation_results.csv` | Cross-validation performance |
| `feature_reduction_results.csv` | Performance across reduced feature sets |

## References

1. Jain, A., et al. (2013). Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. *APL Materials*, 1, 011002. https://doi.org/10.1063/1.4812323

2. Ward, L., et al. (2018). Matminer: An open source toolkit for materials data mining. *Computational Materials Science*, 152, 60–69. https://doi.org/10.1016/j.commatsci.2018.05.018

3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

4. Materials Project. https://materialsproject.org/

5. Scikit-learn Documentation. https://scikit-learn.org/

6. Matminer Documentation. https://hackingmaterials.lbl.gov/matminer/