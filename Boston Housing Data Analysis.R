# ===============================================================================
# Boston Housing Data Analysis - Linear Regression Models
# Author: Carter DuBois
# Description: Comprehensive analysis of Boston housing data using multiple
# linear regression models with model comparison and validation for BSAN 440.
# ===============================================================================

# Load required libraries
library(MASS)
library(boot)

# Load the Boston Housing dataset
data("Boston")
?Boston  # View dataset description and variable definitions

# ===============================================================================
# EXPLORATORY DATA ANALYSIS
# ===============================================================================

# Dataset structure and summary
print(paste("Dataset Dimensions:", paste(dim(Boston), collapse = " x ")))
print(paste("Variables:", paste(names(Boston), collapse = ", ")))

# Display data structure
str(Boston)

# Summary statistics
summary(Boston)

# Pairwise scatter plots for all variables (note: may be cluttered with many variables)
pairs(Boston, main = "Pairwise Scatter Plots - All Variables")

# Focus on key variables for clearer visualization
selected_vars <- Boston[, c("medv", "crim", "rm", "lstat")]
pairs(selected_vars, main = "Key Variables: medv, crim, rm, lstat")

# ===============================================================================
# SIMPLE LINEAR REGRESSION
# ===============================================================================

# Model 0: Simple linear regression (medv ~ rm)

# Scatter plot with regression line
plot(medv ~ rm, data = Boston, 
     xlab = "Average Number of Rooms per House",
     ylab = "Median Home Value ($1000s)", 
     main = "Median Home Value vs. Average Number of Rooms",
     pch = 16, col = "steelblue")

# Fit simple linear regression model
model_0 <- lm(medv ~ rm, data = Boston)

# Add regression line to plot
abline(model_0, col = "red", lty = 2, lwd = 2)
legend("topleft", legend = "Regression Line", col = "red", lty = 2, lwd = 2)

# Model summary
summary_model_0 <- summary(model_0)
print(summary_model_0)

# Extract key metrics
print(model_0$coefficients)
print(paste("Residual Standard Error (RMSE):", round(summary_model_0$sigma, 3)))
print(paste("Adjusted R-squared:", round(summary_model_0$adj.r.squared, 3)))
print(paste("AIC:", round(AIC(model_0), 2)))
print(paste("BIC:", round(BIC(model_0), 2)))

# Confidence intervals for coefficients
print("Confidence Intervals for Coefficients:")
print(confint(model_0))

# ===============================================================================
# MULTIPLE LINEAR REGRESSION
# ===============================================================================

# Model 1: Multiple regression with three predictors

# Visualize relationships between selected variables
pairs(selected_vars, main = "Relationships: medv, crim, rm, lstat")

# Fit multiple regression model
model_1 <- lm(medv ~ crim + rm + lstat, data = Boston)
summary_model_1 <- summary(model_1)
print(summary_model_1)

# Model 1 performance metrics
cat("\n--- Model 1 Performance Metrics ---\n")
cat("Adjusted R-squared:", summary_model_1$adj.r.squared, "\n")
cat("Residual Standard Error:", summary_model_1$sigma, "\n")
cat("Residual Variance:", summary_model_1$sigma^2, "\n")
cat("AIC:", AIC(model_1), "\n")
cat("BIC:", BIC(model_1), "\n")

# ===============================================================================
# MODEL COMPARISON: Simple vs Multiple Regression
# ===============================================================================

cat("\n=== MODEL COMPARISON: Model 0 vs Model 1 ===\n")

# Calculate Mean Squared Error for both models
mse_0 <- mean(resid(model_0)^2)
mse_1 <- mean(resid(model_1)^2)

comparison_df <- data.frame(
  Model = c("Model_0 (Simple)", "Model_1 (Multiple)"),
  Variables = c("rm", "crim + rm + lstat"),
  Adj_R_Squared = c(summary_model_0$adj.r.squared, summary_model_1$adj.r.squared),
  RMSE = c(summary_model_0$sigma, summary_model_1$sigma),
  MSE = c(mse_0, mse_1),
  AIC = c(AIC(model_0), AIC(model_1)),
  BIC = c(BIC(model_0), BIC(model_1))
)

print(comparison_df)

# ===============================================================================
# MODEL DIAGNOSTICS
# ===============================================================================

cat("\n=== MODEL DIAGNOSTICS FOR MODEL 1 ===\n")

# Residuals vs Fitted plot
plot(model_1$fitted.values, model_1$residuals, 
     col = "steelblue", pch = 16,
     xlab = "Fitted Values", ylab = "Residuals",
     main = "Residuals vs Fitted Values")
abline(h = 0, col = "red", lty = 2)

# Comprehensive diagnostic plots
par(mfrow = c(2, 2))
plot(model_1, main = "Model 1 Diagnostics")
par(mfrow = c(1, 1))  # Reset plot layout

# Cook's Distance analysis
cook_d <- cooks.distance(model_1)
n <- nrow(Boston)
threshold <- 4/n

cat("Cook's Distance Analysis:\n")
cat("Threshold (4/n):", threshold, "\n")
cat("Influential points (Cook's D > 4/n):", which(cook_d > threshold), "\n")
cat("Highly influential points (Cook's D > 0.5):", which(cook_d > 0.5), "\n")

# ===============================================================================
# FULL MODEL WITH ALL VARIABLES
# ===============================================================================

# Model 2: Using all available predictors
cat("\n=== FULL MODEL WITH ALL VARIABLES ===\n")
model_2 <- lm(medv ~ ., data = Boston)
summary_model_2 <- summary(model_2)
print(summary_model_2)

cat("\nNote: Check for insignificant variables (p-value > 0.05)\n")

# Model 3: Remove insignificant variables (indus and age)
cat("\n=== REFINED MODEL (Removing Insignificant Variables) ===\n")
cat("Removing: indus and age (p-values > 0.05)\n")

model_3 <- lm(medv ~ . - indus - age, data = Boston)
summary_model_3 <- summary(model_3)
print(summary_model_3)

# ===============================================================================
# MODEL VALIDATION: TRAIN/TEST SPLIT
# ===============================================================================

cat("\n=== MODEL VALIDATION: TRAIN/TEST SPLIT ===\n")
cat("Training: 90% | Testing: 10%\n")

# Set seed for reproducibility
set.seed(123)

# Create train/test split
train_indices <- sample(nrow(Boston), nrow(Boston) * 0.9)
boston_train <- Boston[train_indices, ]
boston_test <- Boston[-train_indices, ]

cat("Training set size:", nrow(boston_train), "\n")
cat("Testing set size:", nrow(boston_test), "\n")

# Function to calculate prediction metrics
calculate_metrics <- function(actual, predicted) {
  mspe <- mean((actual - predicted)^2)
  mae <- mean(abs(actual - predicted))
  mape <- mean(abs((actual - predicted) / actual)) * 100
  return(list(MSPE = mspe, MAE = mae, MAPE = mape))
}

# Evaluate all models on test data
models <- list(
  "Model_0" = lm(medv ~ rm, data = boston_train),
  "Model_1" = lm(medv ~ crim + rm + lstat, data = boston_train),
  "Model_2" = lm(medv ~ ., data = boston_train),
  "Model_3" = lm(medv ~ . - indus - age, data = boston_train)
)

# Generate predictions and calculate metrics
results <- data.frame()

for (model_name in names(models)) {
  model <- models[[model_name]]
  predictions <- predict(model, newdata = boston_test)
  metrics <- calculate_metrics(boston_test$medv, predictions)
  
  results <- rbind(results, data.frame(
    Model = model_name,
    MSPE = metrics$MSPE,
    MAE = metrics$MAE,
    MAPE = metrics$MAPE
  ))
}

cat("\n--- Model Performance on Test Data ---\n")
print(results)

# Example: Confidence intervals for predictions
cat("\n--- Example: Confidence Intervals for New Predictions ---\n")
new_data <- data.frame(rm = c(5, 7, 10))
predictions_ci <- predict(models$Model_0, newdata = new_data, interval = "confidence")
print(predictions_ci)

# ===============================================================================
# CROSS-VALIDATION
# ===============================================================================

cat("\n=== 10-FOLD CROSS-VALIDATION ===\n")

# Convert models to GLM format for cross-validation
glm_model_2 <- glm(medv ~ ., data = Boston)
glm_model_3 <- glm(medv ~ . - indus - age, data = Boston)

# Perform 10-fold cross-validation
set.seed(123)  # For reproducibility
cv_model_2 <- cv.glm(data = Boston, glmfit = glm_model_2, K = 10)$delta[2]
cv_model_3 <- cv.glm(data = Boston, glmfit = glm_model_3, K = 10)$delta[2]

cat("Cross-Validation Results (Mean Squared Prediction Error):\n")
cat("Model 2 (All variables):", cv_model_2, "\n")
cat("Model 3 (Without indus & age):", cv_model_3, "\n")

# ===============================================================================
# SUMMARY AND RECOMMENDATIONS
# ===============================================================================

cat("\n=== ANALYSIS SUMMARY ===\n")
cat("1. Model 1 (multiple regression) significantly outperforms Model 0 (simple regression)\n")
cat("2. Including all variables (Model 2) may lead to overfitting\n")
cat("3. Model 3 (refined) shows good balance between complexity and performance\n")
cat("4. Cross-validation provides robust performance estimates\n")
cat("5. Key predictors: rm (rooms), lstat (% lower status), crim (crime rate)\n")

cat("\n=== MODEL ASSUMPTIONS CHECK ===\n")
cat("1. Linearity: Check residuals vs fitted plots\n")
cat("2. Independence: Examine residual patterns\n")
cat("3. Homoscedasticity: Look for constant variance in residuals\n")
cat("4. Normality: Q-Q plots should show straight line\n")
cat("5. No multicollinearity: Check correlation between predictors\n")

cat("\nAnalysis completed successfully!\n")
