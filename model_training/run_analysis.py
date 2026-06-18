import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

# Import all models for comparison
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

import warnings
warnings.filterwarnings('ignore')
plt.style.use('ggplot')

print("--- [Step 1] Loading and Preprocessing Data ---")

# Load the dataset
try:
    df = pd.read_csv('Nutrition__Physical_Activity__and_Obesity_-_Behavioral_Risk_Factor_Surveillance_System.csv')
except FileNotFoundError:
    print("Error: Dataset CSV not found. Make sure it's in the same folder.")
    exit()

# Clean and Filter
df_clean = df.dropna(subset=['Data_Value'])

# --- [Step 2] Generating EDA Charts ---
print("--- [Step 2] Generating EDA Charts ---")

# Chart 1: Income vs Obesity
try:
    obesity_income = df_clean[
        (df_clean['Topic'] == 'Obesity / Weight Status') &
        (df_clean['Question'] == 'Percent of adults aged 18 years and older who have obesity') &
        (df_clean['StratificationCategory1'] == 'Income')
    ]
    income_obesity_agg = obesity_income.groupby('Stratification1')['Data_Value'].mean().sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=income_obesity_agg.values, y=income_obesity_agg.index, hue=income_obesity_agg.index, palette='Reds_r', legend=False)
    plt.title(f'Obesity Rates by Income Level')
    plt.xlabel('Obesity Percentage')
    plt.ylabel('Income Bracket')
    plt.tight_layout()
    plt.savefig('income_obesity.png')
    print("   ... 'income_obesity.png' saved.")
except Exception as e:
    print(f"Error generating income chart: {e}")


# Pivot for ML
df_pivot = df_clean.pivot_table(index=['YearStart', 'LocationDesc', 'Stratification1'], 
                                columns='Question', 
                                values='Data_Value').reset_index()

# Map column names
column_map = {
    'Percent of adults aged 18 years and older who have obesity': 'Obesity_Pct',
    'Percent of adults who engage in no leisure-time physical activity': 'Inactivity_Pct',
    'Percent of adults who report consuming vegetables less than one time daily': 'Low_Veg_Pct'
}
df_pivot = df_pivot.rename(columns=lambda x: column_map[x] if x in column_map else x)

# Filter for the columns we need for ML
ml_df = df_pivot[['Obesity_Pct', 'Inactivity_Pct', 'Low_Veg_Pct']]
ml_df.dropna(inplace=True)

# Chart 2: Correlation Plot
try:
    plt.figure(figsize=(8, 6))
    sns.regplot(data=ml_df, x='Inactivity_Pct', y='Obesity_Pct', 
                scatter_kws={'alpha':0.3, 'color':'blue'}, 
                line_kws={'color':'red'})
    plt.title('Correlation: Physical Inactivity vs. Obesity')
    plt.xlabel('Percentage of Inactive Adults')
    plt.ylabel('Percentage of Adults with Obesity')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('correlation_plot.png')
    print("   ... 'correlation_plot.png' saved.")
except Exception as e:
    print(f"Error generating correlation plot: {e}")

# --- [Step 3] Training All Models & Generating Comparison Chart ---
print("--- [Step 3] Training Models & Generating Comparison ---")

# Create Target Variable
threshold = 33.0
ml_df['Diagnosis'] = ml_df['Obesity_Pct'].apply(lambda x: 1 if x >= threshold else 0)

# Define X (Features) and y (Target)
X = ml_df[['Inactivity_Pct', 'Low_Veg_Pct']]
y = ml_df['Diagnosis']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- NOTE: We DO NOT scale for Tree/Naive Bayes, but WILL scale for SVM/LR/KNN ---
# This is professional practice.
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize Models
models = {
    'Logistic Regression': (LogisticRegression(), X_train_scaled, X_test_scaled),
    'KNN': (KNeighborsClassifier(), X_train_scaled, X_test_scaled),
    'SVM': (SVC(), X_train_scaled, X_test_scaled),
    'Naive Bayes': (GaussianNB(), X_train, X_test), # Uses unscaled data
    'Decision Tree': (DecisionTreeClassifier(max_depth=5, random_state=42), X_train, X_test), # Unscaled
    'Random Forest': (RandomForestClassifier(random_state=42), X_train, X_test) # Unscaled
}

# Train and Evaluate
results = []
for name, (model, X_tr, X_te) in models.items():
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    test_acc = accuracy_score(y_test, y_pred)
    results.append({'Algorithm': name, 'Test Accuracy': test_acc})

# Chart 3: Algorithm Comparison
try:
    results_df = pd.DataFrame(results).sort_values(by='Test Accuracy', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Test Accuracy', y='Algorithm', data=results_df, hue='Algorithm', palette='viridis', legend=False)
    plt.title('Comparison of Algorithm Accuracies')
    plt.xlabel('Test Accuracy')
    plt.ylabel('Algorithm')
    plt.xlim(0.5, 1.0) # Set x-axis limit
    
    # Add text labels
    for index, row in results_df.iterrows():
        plt.text(row['Test Accuracy'] + 0.01, index, f"{row['Test Accuracy'] * 100:.1f}%", va='center')
        
    plt.tight_layout()
    plt.savefig('algorithm_comparison.png')
    print("   ... 'algorithm_comparison.png' saved.")
except Exception as e:
    print(f"Error generating algorithm comparison: {e}")


# --- [Step 4] Exporting Logic for Website ---
print("\n--- [Step 4] Exporting Model Logic for Website ---")

# Create a simple, interpretable Decision Tree (max_depth=3)
tree_model = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_model.fit(X_train, y_train) # Use unscaled data
accuracy = tree_model.score(X_test, y_test)
print(f"   ... Website Demo Model Accuracy (Decision Tree, max_depth=3): {accuracy * 100:.2f}%")

# Export the rules as text
feature_names = ['Inactivity_Pct', 'Low_Veg_Pct']
tree_rules = export_text(tree_model, feature_names=feature_names)

print("\n--- MODEL LOGIC (for index.html) ---")
print("This logic is already built into your index.html file.")
print("--------------------------------------------------")
print(tree_rules)
print("--------------------------------------------------")
print("\n--- [COMPLETE] All charts generated. You can now open index.html! ---")
