import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def train_linear_regression_model(X, y, test_size=0.2, random_state=42):
    """
    Train a linear regression model on the provided data.

    Parameters:
    X (array-like): Feature matrix
    y (array-like): Target values
    test_size (float): Proportion of data to use for testing (default: 0.2)
    random_state (int): Random state for reproducibility (default: 42)

    Returns:
    dict: Dictionary containing the trained model, predictions, and metrics
    """
    try:
        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Create and train the linear regression model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Make predictions on the test set
        y_pred = model.predict(X_test)

        # Calculate mean squared error
        mse = mean_squared_error(y_test, y_pred)

        # Return results
        return {
            'model': model,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred,
            'mse': mse,
            'coefficients': model.coef_,
            'intercept': model.intercept_
        }

    except Exception as e:
        raise ValueError(f"Error training linear regression model: {str(e)}")

# Example usage
if __name__ == "__main__":
    # Generate sample data
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10  # 100 samples, 1 feature
    y = 2 * X.flatten() + 1 + np.random.randn(100) * 0.5  # y = 2x + 1 + noise

    # Train the model
    results = train_linear_regression_model(X, y)

    # Print results
    print("Linear Regression Results:")
    print(f"Mean Squared Error: {results['mse']:.4f}")
    print(f"Coefficients: {results['coefficients']}")
    print(f"Intercept: {results['intercept']:.4f}")
    print(f"Expected coefficient: ~2.0, Expected intercept: ~1.0")