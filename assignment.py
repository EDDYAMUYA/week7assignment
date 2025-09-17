# Analysis of the Iris Dataset using Pandas and Matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("="*50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*50)

try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore data structure
    print("\nData types:")
    print(df.dtypes)
    
    print("\nDataset information:")
    print(df.info())
    
    # Check for missing values
    print("\nMissing values in each column:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    # Clean the dataset (though Iris dataset typically has no missing values)
    if missing_values.sum() > 0:
        df = df.dropna()
        print(f"\nDropped {missing_values.sum()} rows with missing values")
    else:
        print("\nNo missing values found in the dataset!")
        
except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\n" + "="*50)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*50)

# Basic statistics
print("Basic statistics for numerical columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
species_means = df.groupby('species').mean()
print(species_means)

# Additional analysis - find the species with largest average sepal length
max_sepal_species = species_means['sepal length (cm)'].idxmax()
print(f"\nSpecies with largest average sepal length: {max_sepal_species}")

# Compare standard deviations
species_std = df.groupby('species').std()
print("\nStandard deviations by species:")
print(species_std)

# Task 3: Data Visualization
print("\n" + "="*50)
print("TASK 3: DATA VISUALIZATION")
print("="*50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')

# 1. Line chart - Using index as pseudo-time series
axes[0, 0].plot(df.index[:50], df['sepal length (cm)'][:50], marker='o', label='Sepal Length')
axes[0, 0].plot(df.index[:50], df['petal length (cm)'][:50], marker='s', label='Petal Length')
axes[0, 0].set_title('Trend of Sepal and Petal Length (First 50 Samples)')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - Average measurements by species
species_means[['sepal length (cm)', 'sepal width (cm)', 
               'petal length (cm)', 'petal width (cm)']].plot(kind='bar', ax=axes[0, 1])
axes[0, 1].set_title('Average Measurements by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Measurement (cm)')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

# 3. Histogram - Distribution of sepal length
axes[1, 0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot - Sepal length vs Petal length colored by species
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    species_data = df[df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'], 
                      alpha=0.7, label=species, c=color)
axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualizations with seaborn for better styling
print("\nAdditional Visualizations with Seaborn:")
plt.figure(figsize=(12, 5))

# Box plot showing distribution of measurements by species
plt.subplot(1, 2, 1)
df_melted = pd.melt(df, id_vars="species", 
                    value_vars=['sepal length (cm)', 'sepal width (cm)', 
                               'petal length (cm)', 'petal width (cm)'])
sns.boxplot(x="variable", y="value", hue="species", data=df_melted)
plt.title('Distribution of Measurements by Species')
plt.xticks(rotation=45)
plt.tight_layout()

plt.subplot(1, 2, 2)
# Correlation heatmap
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Numerical Features')

plt.tight_layout()
plt.show()

# Findings and Observations
print("\n" + "="*50)
print("FINDINGS AND OBSERVATIONS")
print("="*50)

print("""
Key Findings from the Iris Dataset Analysis:

1. Data Quality: The Iris dataset is clean with no missing values and well-structured data.

2. Species Differences:
   - Setosa species has the largest sepal width but smallest petal measurements
   - Virginica has the largest sepal and petal lengths
   - Versicolor falls in between for most measurements

3. Correlations:
   - Strong positive correlation between petal length and petal width
   - Moderate correlation between sepal length and petal measurements
   - Sepal width shows weaker correlations with other features

4. Distributions:
   - Sepal length appears to have a roughly normal distribution
   - Different species show distinct measurement clusters, making them separable

5. Visualization Insights:
   - The scatter plot clearly shows three distinct clusters corresponding to the three species
   - Box plots reveal that setosa has notably different petal measurements compared to the other species

This analysis demonstrates that the three iris species can be distinguished based on their 
sepal and petal measurements, which is why this dataset is commonly used for classification tasks.
""")

# Save the cleaned dataset (optional)
df.to_csv('cleaned_iris_dataset.csv', index=False)
print("Analysis completed and results saved!")