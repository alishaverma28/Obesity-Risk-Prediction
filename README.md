# Obesity Risk Prediction & Insights Dashboard

## Project Overview

This project is an end-to-end Data Analytics and Machine Learning solution developed to analyze obesity trends, identify key contributing factors, compare multiple machine learning algorithms, and provide an interactive dashboard for obesity risk prediction.

The project combines:

* Exploratory Data Analysis (EDA)
* Data Visualization
* Machine Learning Model Development
* Model Comparison and Evaluation
* Model Deployment using Flask
* Interactive Dashboard for Real-Time Predictions

The objective is to understand the relationship between obesity, physical inactivity, dietary habits, demographic factors, and geographical locations while demonstrating a complete machine learning workflow from data analysis to deployment.

---

## Problem Statement

Obesity is a major public health concern that increases the risk of several chronic diseases. The goal of this project is to:

* Analyze obesity-related behavioral and demographic data.
* Identify factors associated with obesity prevalence.
* Build machine learning models to classify obesity risk.
* Compare different classification algorithms.
* Deploy the trained model through a web application for real-time prediction.

---

## Dataset

Dataset Used:

Nutrition, Physical Activity, and Obesity - Behavioral Risk Factor Surveillance System (BRFSS)

The dataset contains information related to:

* Obesity prevalence
* Physical inactivity
* Dietary habits
* Demographic categories
* Geographic locations
* Multiple years of observations

---

# Project Architecture

Data Collection
↓
Data Cleaning & Preprocessing
↓
Exploratory Data Analysis (EDA)
↓
Feature Engineering
↓
Machine Learning Model Training
↓
Model Evaluation & Comparison
↓
Model Serialization (.pkl)
↓
Flask Deployment
↓
Interactive Dashboard

---

## Module 1: Obesity Risk Classification

### Objective

Perform exploratory data analysis and develop machine learning models capable of classifying obesity risk.

### Data Preprocessing

The following preprocessing steps were performed:

* Handling missing values
* Filtering relevant obesity-related indicators
* Data aggregation
* Feature selection
* Creation of target variable

### Exploratory Data Analysis

Three major visualizations were created:

### 1. Income vs Obesity Analysis

Purpose:

* Analyze obesity prevalence across income groups.
* Identify socioeconomic patterns associated with obesity.

Output:

income_obesity.png

---

### 2. Physical Inactivity vs Obesity Correlation

Purpose:

* Study the relationship between inactivity and obesity.
* Understand whether inactivity contributes significantly to obesity rates.

Output:

correlation_plot.png

---

### 3. Machine Learning Algorithm Comparison

Purpose:

Compare performance of multiple classification algorithms.

Output:

algorithm_comparison.png

---

## Machine Learning Models Evaluated

The following algorithms were trained and evaluated:

### Logistic Regression

* Baseline linear classification model.
* Easy to interpret.

### K-Nearest Neighbors (KNN)

* Instance-based learning algorithm.
* Classifies based on nearest observations.

### Support Vector Machine (SVM)

* Effective for high-dimensional classification problems.
* Uses decision boundaries to separate classes.

### Naive Bayes

* Probabilistic classification model.
* Assumes feature independence.

### Decision Tree

* Rule-based model.
* Highly interpretable and suitable for deployment.

### Random Forest

* Ensemble learning algorithm.
* Reduces overfitting and improves prediction accuracy.

---

## Model Evaluation

Models were evaluated using:

* Train-Test Split
* Accuracy Score

The final comparison chart highlights the relative performance of all algorithms.

---

## Why Decision Tree Was Used for Deployment

Although ensemble models may achieve higher accuracy, Decision Trees provide:

* Explainable predictions
* Easy rule extraction
* Simple integration into web applications

The trained tree logic was exported and utilized for web-based prediction.

---

# Module 2: Obesity Insights Dashboard

## Objective

Provide an interactive user interface for predicting obesity risk using the trained machine learning model.

---

## Technologies Used

Backend:

* Flask
* Python

Frontend:

* HTML
* CSS
* JavaScript

Machine Learning:

* Scikit-learn
* Joblib

---

## Dashboard Features

### Risk Predictor

Users can provide:

* Year
* Location
* Gender
* Age Group
* Income Group
* Race/Ethnicity

The application preprocesses the input and predicts obesity risk using the trained model.

---

### Historical Insights

Allows exploration of obesity-related trends and patterns across demographic groups.

---

### Data Visualizations

Displays charts generated during exploratory data analysis.

---

### Interactive User Experience

Provides real-time predictions through a Flask API endpoint.

---

## Deployment Workflow

User Input
↓
Data Validation
↓
Label Encoding
↓
Feature Scaling
↓
Machine Learning Prediction
↓
Prediction Returned via API
↓
Displayed on Dashboard

---

## Technical Skills Demonstrated

### Programming

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn
* Classification Algorithms
* Model Evaluation
* Feature Engineering

### Deployment

* Flask
* REST API Development
* Model Serialization using Joblib

### Frontend

* HTML
* CSS
* JavaScript

---

## Project Structure

Obesity-Risk-Prediction/

├── data/

├── notebooks/

│ └── Obesity_Risk_Prediction.ipynb

├── model_training/

│ └── run_analysis.py

├── dashboard/

│ ├── app.py

│ ├── templates/

│ ├── static/

│ └── obesity_model.pkl

├── outputs/

├── Reports/


└── README.md

---

## Key Outcomes

* Performed comprehensive exploratory data analysis on obesity-related data.
* Compared six machine learning classification algorithms.
* Identified important relationships between inactivity, diet, and obesity.
* Developed an interpretable Decision Tree classification system.
* Built a Flask-based dashboard for real-time obesity risk prediction.
* Demonstrated an end-to-end machine learning project lifecycle from analysis to deployment.

---

## Future Improvements

* Hyperparameter tuning using GridSearchCV.
* Cross-validation for improved model reliability.
* Cloud deployment using AWS or Azure.
* Real-time database integration.
* Enhanced interactive visualizations using Power BI or Plotly.
* Deep learning-based predictive models.

---

## Author

Alisha Verma

Data Analyst | Data Science Enthusiast | Machine Learning Learner
