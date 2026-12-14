# Fuel Efficiency: Linear Regression from Scratch
Anneliise Larson  
Texas Christian University  
COSC 50523 – Deep Learning | Fall 2026

Predicts a car's fuel efficiency (`mpg`) from its weight, horsepower and acceleration using the [Auto MPG dataset](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv) (392 cars after dropping missing values). Linear regression is implemented from scratch with gradient descent, without using a modeling library for the fitting itself.

## Contents

1. **Data exploration**: summary statistics and a weight vs. mpg scatter plot.
2. **Feature standardization** using training-set mean and standard deviation only, so no information leaks from the test set.
3. **Univariate regression with loops** (`weight` -> `mpg`): cost function and gradient descent written out step by step.
4. **Univariate regression, vectorized** with NumPy, plus a timing comparison against the loop version (about 18x faster in the recorded run).
5. **Multivariate regression** on `weight`, `horsepower` and `acceleration`, using a bias column and the matrix form of gradient descent.
6. **Prediction** for a new car from the learned parameters.

Each model is trained with an 80/20 train/test split (`random_state=42`), and loss curves and fitted lines are plotted.

## Running it

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook fuel_efficiency_linear_regression.ipynb
```

The notebook downloads the dataset from the URL above, so an internet connection is needed. It also runs in Google Colab.
