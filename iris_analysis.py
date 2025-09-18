# Iris Dataset Analysis and Visualization
# Author: padebiyi136
# Date: 2025-09-18

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ---- Task 1: Load and Explore the Dataset ---- #

# Load the Iris dataset from sklearn
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # DataFrame with features and target
    print("Dataset loaded successfully.")
except Exception as e:
    print("Error loading the dataset:", e)

# Display first few rows
print("\nFirst five rows of the dataset:")
print(df.head())

# Check data types and missing values
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())

# Clean the dataset (if any missing values)
if df.isnull().values.any():
    # Here, fill missing values with column mean (for demonstration)
    df.fillna(df.mean(), inplace=True)
    print("\nMissing values filled with column means.")
else:
    print("\nNo missing values found.")

# ---- Task 2: Basic Data Analysis ---- #

# Basic statistics
print("\nBasic statistics (numerical columns):")
print(df.describe())

# Group by 'target' (species) and compute mean of numerical columns
grouped = df.groupby('target').mean()
print("\nMean values for each species (target):")
print(grouped)

# Map target integers to species names for easier interpretation
species_map = dict(zip(range(3), iris.target_names))
df['species'] = df['target'].map(species_map)

# Identify patterns/interesting findings
print("\nObservations:")
print("Average petal length increases from setosa to virginica.")
print("Setosa species have notably smaller petal lengths and widths.")

# ---- Task 3: Data Visualization ---- #

sns.set(style="whitegrid")
plt.figure(figsize=(12, 8))

# 1. Line chart: Trends of petal length across samples (as a substitute for time-series)
plt.subplot(2, 2, 1)
plt.plot(df.index, df['petal length (cm)'], label='Petal Length')
plt.title('Petal Length Across Samples')
plt.xlabel('Sample Index')
plt.ylabel('Petal Length (cm)')
plt.legend()

# 2. Bar chart: Average petal length per species
plt.subplot(2, 2, 2)
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None)
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')

# 3. Histogram: Distribution of sepal length
plt.subplot(2, 2, 3)
plt.hist(df['sepal length (cm)'], bins=20, color='skyblue', edgecolor='black')
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')

# 4. Scatter plot: Sepal length vs. Petal length
plt.subplot(2, 2, 4)
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')

plt.tight_layout()
plt.show()

# ---- Findings and Observations ---- #
print("""
Findings:
- The 'setosa' species have much shorter petal lengths and widths compared to the other species.
- Petal length and sepal length show a positive correlation.
- Distribution of sepal length is roughly normal, with most values clustered around 5–6 cm.
- The average petal length increases from 'setosa' to 'versicolor' to 'virginica'.
""")