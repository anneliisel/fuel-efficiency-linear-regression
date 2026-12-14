# Fuel Efficiency: Linear Regression from Scratch
Anneliise Larson  
Texas Christian University  
COSC 50523 – Deep Learning | Fall 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anneliisel/fuel-efficiency-linear-regression/blob/main/fuel_efficiency_linear_regression.ipynb)

Predicts a car's fuel efficiency (`mpg`) from its weight, horsepower and acceleration using the [Auto MPG dataset](https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv) (392 cars after dropping missing values). Linear regression is implemented from scratch with gradient descent, without using a modeling library for the fitting itself.

## Contents

1. **Data exploration**: summary statistics and a weight vs. mpg scatter plot.
2. **Feature standardization** using training-set mean and standard deviation only, so no information leaks from the test set.
3. **Univariate regression with loops** (`weight` -> `mpg`): cost function and gradient descent written out step by step.
4. **Univariate regression, vectorized** with NumPy, plus a timing comparison against the loop version (about 18x faster in the recorded run).
5. **Multivariate regression** on `weight`, `horsepower` and `acceleration`, using a bias column and the matrix form of gradient descent.
6. **Prediction** for a new car from the learned parameters.

Each model is trained with an 80/20 train/test split (`random_state=42`), and loss curves and fitted lines are plotted.

## Results

Cost is J = MSE / 2 on the training set (lower is better).

| Model | Features | Training cost |
|---|---|---|
| Univariate (vectorized) | `weight` | 9.52 |
| Multivariate (vectorized) | `weight`, `horsepower`, `acceleration` | 8.99 |

- **Weight and fuel efficiency are negatively related.** In the univariate model the learned weight coefficient is about -6.6, so each standard deviation of added weight (roughly 840 lb) lowers predicted MPG by about 6.6.
- **Adding horsepower and acceleration lowered the training cost** from 9.52 to 8.99.
- **Vectorization was about 18x faster** than the loop version in the recorded run (0.246 s vs. 0.013 s for 400 iterations).
- **Example prediction:** a 3000 lb car with 120 hp and an acceleration of 15 is predicted at about 22.6 MPG.

<p>
  <img src="images/fitted_line.png" width="48%" alt="Fitted regression line of MPG against normalized weight on the training data">
  <img src="images/multivariate_loss_curve.png" width="48%" alt="Loss curve of the multivariate model over 200 iterations">
</p>

## Limitations and next steps

- The dataset is small (392 cars) and uses a single 80/20 split, so results may shift with a different split.
- The multivariate model is reported on training cost only. Evaluating it on the held-out test set, with metrics such as RMSE and R², is the natural next step.
- Weight and horsepower are correlated, and the weight-MPG relationship looks slightly curved in the scatter plot, so a transformed feature or a nonlinear model may fit better.

## Running it

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook fuel_efficiency_linear_regression.ipynb
```

The notebook downloads the dataset from the URL above, so an internet connection is needed. It also runs in Google Colab.
