import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind

plt.style.use('ggplot')
df = pd.read_csv("Teen_Mental_Health_Dataset.csv")
print("\nFIRST 5 ROWS")
print(df.head())

print("\nLAST 5 ROWS")
print(df.tail())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns)

print("\nDATA TYPES")
print(df.dtypes)

print("\nINFO")
print(df.info())

print("\nUNIQUE VALUES IN EACH COLUMN")
print(df.nunique())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Matrix")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['age'], bins=10, kde=True)
plt.title("Age Distribution")
plt.show()

plt.figure(figsize=(6,5))
sns.countplot(x='gender', data=df)
plt.title("Gender Distribution")
plt.show()

plt.figure(figsize=(6,5))
sns.countplot(x='depression_label', data=df)
plt.title("Depression Label Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['daily_social_media_hours'], kde=True)
plt.title("Daily Social Media Usage")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x='platform_usage', data=df)
plt.title("Platform Usage")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['stress_level'], bins=10)
plt.title("Stress Level Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['anxiety_level'], bins=10)
plt.title("Anxiety Level Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['addiction_level'], bins=10)
plt.title("Addiction Level Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='depression_label',
    y='sleep_hours',
    data=df
)
plt.title("Sleep Hours vs Depression")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='depression_label',
    y='daily_social_media_hours',
    data=df
)
plt.title("Social Media Usage vs Depression")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='depression_label',
    y='physical_activity',
    data=df
)
plt.title("Physical Activity vs Depression")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='depression_label',
    y='academic_performance',
    data=df
)
plt.title("Academic Performance vs Depression")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(
    x='depression_label',
    y='stress_level',
    data=df
)
plt.title("Stress Level vs Depression")
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(
    x='daily_social_media_hours',
    y='sleep_hours',
    hue='depression_label',
    data=df
)
plt.title("Social Media Hours vs Sleep Hours")
plt.show()

print("\nHYPOTHESIS TEST")

depressed = df[df['depression_label']==1]['daily_social_media_hours']
non_depressed = df[df['depression_label']==0]['daily_social_media_hours']

t_stat,p_value = ttest_ind(
    depressed,
    non_depressed
)

print("T Statistic:", t_stat)
print("P Value:", p_value)

if p_value < 0.05:
    print("Significant difference found")
else:
    print("No significant difference found")

plt.figure(figsize=(8,5))
sns.boxplot(
    y='daily_social_media_hours',
    data=df
)
plt.title("Outliers in Social Media Usage")
plt.show()

print("\nAVERAGE VALUES BY DEPRESSION LABEL")
print(
    df.groupby('depression_label').mean(
        numeric_only=True
    )
)

cross_tab = pd.crosstab(
    df['platform_usage'],
    df['depression_label']
)

print("\nPLATFORM VS DEPRESSION")
print(cross_tab)

cross_tab.plot(kind='bar', figsize=(8,5))
plt.title("Platform Usage vs Depression")
plt.show()
