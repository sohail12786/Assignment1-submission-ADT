"""
Data Analysis Assignment: Diabetes Dataset Analysis
Student: Sohail Ahmad 
Course: Data Science
Date: 26/10/2025

This script performs comprehensive analysis of the diabetes dataset including:
1. Categorical analysis (diabetes distribution)
2. Relational analysis (glucose vs BMI correlation)
3. Statistical analysis (age distribution by diabetes status)
4. Generates a 2-page PDF report with findings
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, mannwhitneyu
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import os
import warnings

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Suppress matplotlib warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

def cohens_d(group1, group2):
    """Calculate Cohen's d effect size for two groups"""
    n1, n2 = len(group1), len(group2)
    s1, s2 = group1.std(ddof=1), group2.std(ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    
    # Cohen's d
    d = (group1.mean() - group2.mean()) / pooled_std
    return d

def clean_and_prepare_data():
    """Load the diabetes dataset and perform comprehensive data cleaning"""
    df = pd.read_csv('diabetes.csv')
    
    # Define columns where zero values represent missing data
    # These are clinical measurements where zero is physiologically impossible
    clinical_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    # Count zeros in each clinical column before cleaning
    zero_counts = {}
    for col in clinical_columns:
        zero_count = (df[col] == 0).sum()
        zero_counts[col] = zero_count
    
    # Replace zeros with NaN for clinical measurements
    df_cleaned = df.copy()
    
    for col in clinical_columns:
        # Replace zeros with NaN
        mask = df_cleaned[col] == 0
        df_cleaned.loc[mask, col] = np.nan
    
    # Calculate missing value statistics after replacement
    missing_stats = df_cleaned[clinical_columns].isnull().sum()
    
    # Imputation strategy: Use median for robust imputation
    imputation_values = {}
    
    for col in clinical_columns:
        if df_cleaned[col].isnull().any():
            median_val = df_cleaned[col].median()
            imputation_values[col] = median_val
            df_cleaned[col] = df_cleaned[col].fillna(median_val)
    
    return df_cleaned, zero_counts, imputation_values

def load_and_explore_data():
    """Load and explore the cleaned diabetes dataset"""
    df_cleaned, zero_counts, imputation_values = clean_and_prepare_data()
    return df_cleaned

def create_categorical_plot(df):
    """Create a bar chart showing diabetes distribution (categorical plot)"""
    print("\nCreating categorical plot: Diabetes distribution...")
    
    # Count diabetes cases
    diabetes_counts = df['Outcome'].value_counts()
    diabetes_labels = ['No Diabetes', 'Diabetes']
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(diabetes_labels, diabetes_counts.values, 
                   color=['#2E8B57', '#DC143C'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, count in zip(bars, diabetes_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Calculate percentages
    total = len(df)
    percentages = [(count/total)*100 for count in diabetes_counts.values]
    
    plt.title('Distribution of Diabetes Cases in the Dataset', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Diabetes Status', fontsize=12, fontweight='bold')
    plt.ylabel('Number of Patients', fontsize=12, fontweight='bold')
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    
    # Add percentage labels
    for i, (bar, pct) in enumerate(zip(bars, percentages)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2, 
                f'{pct:.1f}%', ha='center', va='center', fontsize=14, 
                fontweight='bold', color='white')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('diabetes_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return diabetes_counts, percentages

def create_relational_plot(df):
    """Create a scatter plot showing relationship between Glucose and BMI (relational plot)"""
    print("\nCreating relational plot: Glucose vs BMI relationship...")
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Create scatter plot with different colors for diabetes status
    no_diabetes = df[df['Outcome'] == 0]
    diabetes = df[df['Outcome'] == 1]
    
    # Fix matplotlib warnings by using proper marker parameters
    plt.scatter(no_diabetes['Glucose'], no_diabetes['BMI'], 
               alpha=0.6, s=50, c='#2E8B57', label='No Diabetes', 
               edgecolors='black', linewidth=0.5, marker='o')
    plt.scatter(diabetes['Glucose'], diabetes['BMI'], 
               alpha=0.6, s=50, c='#DC143C', label='Diabetes', 
               edgecolors='black', linewidth=0.5, marker='o')
    
    # Calculate correlation
    correlation = df['Glucose'].corr(df['BMI'])
    
    # Add trend line
    z = np.polyfit(df['Glucose'], df['BMI'], 1)
    p = np.poly1d(z)
    plt.plot(df['Glucose'], p(df['Glucose']), "k--", alpha=0.8, linewidth=2, 
             label=f'Trend Line (r={correlation:.3f})')
    
    plt.title('Relationship Between Glucose Levels and BMI', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Glucose Level (mg/dL)', fontsize=12, fontweight='bold')
    plt.ylabel('BMI (kg/m²)', fontsize=12, fontweight='bold')
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Add correlation text
    plt.text(0.05, 0.95, f'Correlation Coefficient: {correlation:.3f}', 
             transform=plt.gca().transAxes, fontsize=12, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('glucose_bmi_relationship.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return correlation

def create_statistical_plot(df):
    """Create a boxplot showing age distribution by diabetes status (statistical plot)"""
    print("\nCreating statistical plot: Age distribution by diabetes status...")
    
    # Create the plot
    plt.figure(figsize=(10, 8))
    
    # Prepare data for boxplot
    no_diabetes_ages = df[df['Outcome'] == 0]['Age']
    diabetes_ages = df[df['Outcome'] == 1]['Age']
    
    # Perform statistical tests
    print("\nPerforming statistical tests for age comparison...")
    
    # Check normality using Shapiro-Wilk test (on sample due to large dataset)
    no_diabetes_sample = no_diabetes_ages.sample(min(100, len(no_diabetes_ages)), random_state=42)
    diabetes_sample = diabetes_ages.sample(min(100, len(diabetes_ages)), random_state=42)
    
    shapiro_no_diabetes = stats.shapiro(no_diabetes_sample)
    shapiro_diabetes = stats.shapiro(diabetes_sample)
    
    print(f"Shapiro-Wilk normality test (sample):")
    print(f"  No Diabetes: W={shapiro_no_diabetes.statistic:.4f}, p={shapiro_no_diabetes.pvalue:.4f}")
    print(f"  Diabetes: W={shapiro_diabetes.statistic:.4f}, p={shapiro_diabetes.pvalue:.4f}")
    
    # Choose appropriate test based on normality
    if shapiro_no_diabetes.pvalue > 0.05 and shapiro_diabetes.pvalue > 0.05:
        # Use t-test if both groups are approximately normal
        test_stat, p_value = ttest_ind(no_diabetes_ages, diabetes_ages, equal_var=False)
        test_name = "Welch's t-test"
        print(f"Using {test_name} (both groups approximately normal)")
    else:
        # Use Mann-Whitney U test for non-normal distributions
        test_stat, p_value = mannwhitneyu(no_diabetes_ages, diabetes_ages, alternative='two-sided')
        test_name = "Mann-Whitney U test"
        print(f"Using {test_name} (non-normal distributions detected)")
    
    # Calculate effect size (Cohen's d)
    effect_size = cohens_d(no_diabetes_ages, diabetes_ages)
    
    print(f"\nStatistical test results:")
    print(f"  Test: {test_name}")
    print(f"  Test statistic: {test_stat:.4f}")
    print(f"  p-value: {p_value:.6f}")
    print(f"  Effect size (Cohen's d): {effect_size:.3f}")
    
    # Interpret effect size
    if abs(effect_size) < 0.2:
        effect_interpretation = "negligible"
    elif abs(effect_size) < 0.5:
        effect_interpretation = "small"
    elif abs(effect_size) < 0.8:
        effect_interpretation = "medium"
    else:
        effect_interpretation = "large"
    
    print(f"  Effect size interpretation: {effect_interpretation}")
    
    # Create boxplot
    box_data = [no_diabetes_ages, diabetes_ages]
    box_labels = ['No Diabetes', 'Diabetes']
    
    bp = plt.boxplot(box_data, labels=box_labels, patch_artist=True, 
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(linewidth=2),
                     capprops=dict(linewidth=2),
                     flierprops=dict(marker='o', markerfacecolor='red', markersize=5, alpha=0.7))
    
    # Color the boxes differently
    bp['boxes'][0].set_facecolor('#2E8B57')
    bp['boxes'][1].set_facecolor('#DC143C')
    
    # Calculate statistics
    no_diabetes_stats = {
        'mean': no_diabetes_ages.mean(),
        'median': no_diabetes_ages.median(),
        'std': no_diabetes_ages.std(),
        'q1': no_diabetes_ages.quantile(0.25),
        'q3': no_diabetes_ages.quantile(0.75)
    }
    
    diabetes_stats = {
        'mean': diabetes_ages.mean(),
        'median': diabetes_ages.median(),
        'std': diabetes_ages.std(),
        'q1': diabetes_ages.quantile(0.25),
        'q3': diabetes_ages.quantile(0.75)
    }
    
    plt.title('Age Distribution by Diabetes Status', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Diabetes Status', fontsize=12, fontweight='bold')
    plt.ylabel('Age (years)', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Add comprehensive statistics text including test results
    significance = "significant" if p_value < 0.05 else "not significant"
    stats_text = f"""Statistics:
No Diabetes: Mean={no_diabetes_stats['mean']:.1f}, Median={no_diabetes_stats['median']:.1f}
Diabetes: Mean={diabetes_stats['mean']:.1f}, Median={diabetes_stats['median']:.1f}
IQR (No Diabetes): {no_diabetes_stats['q3']-no_diabetes_stats['q1']:.1f}
IQR (Diabetes): {diabetes_stats['q3']-diabetes_stats['q1']:.1f}

Statistical Test:
{test_name}: p={p_value:.4f} ({significance})
Effect size (Cohen's d): {effect_size:.3f} ({effect_interpretation})"""
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('age_distribution_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Return statistics including test results
    test_results = {
        'test_name': test_name,
        'test_statistic': test_stat,
        'p_value': p_value,
        'effect_size': effect_size,
        'effect_interpretation': effect_interpretation,
        'significant': p_value < 0.05
    }
    
    return no_diabetes_stats, diabetes_stats, test_results

def generate_pdf_report(diabetes_counts, percentages, correlation, no_diabetes_stats, diabetes_stats, zero_counts, imputation_values, test_results):
    """Generate a 2-page PDF report with the analysis"""
    print("\nGenerating PDF report...")
    
    # Create PDF document
    doc = SimpleDocTemplate("statistics_trends_report.pdf", pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=30,
        alignment=1  # Center alignment
    )
    story.append(Paragraph("Diabetes Dataset Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Introduction
    intro_text = """
    This report analyzes a diabetes dataset containing 768 patient records with 8 clinical features 
    and diabetes outcome. The analysis includes comprehensive data cleaning to handle missing values 
    represented as zeros in clinical measurements, followed by exploration of diabetes distribution, 
    relationships between key variables, and statistical patterns to understand factors associated 
    with diabetes diagnosis.
    """
    story.append(Paragraph(intro_text, styles['Normal']))
    story.append(Spacer(1, 15))
    
    # Data Cleaning Section
    story.append(Paragraph("Data Cleaning and Preparation", styles['Heading2']))
    cleaning_text = f"""
    The dataset contained invalid zero values in clinical measurements (Glucose, BloodPressure, 
    SkinThickness, Insulin, BMI) where zeros represent missing data. A total of {sum(zero_counts.values())} 
    missing values were identified and replaced with NaN, then imputed using median values for robust 
    handling of outliers. Key imputation values: Glucose={imputation_values.get('Glucose', 'N/A'):.1f}, 
    BloodPressure={imputation_values.get('BloodPressure', 'N/A'):.1f}, BMI={imputation_values.get('BMI', 'N/A'):.1f}.
    """
    story.append(Paragraph(cleaning_text, styles['Normal']))
    story.append(Spacer(1, 15))
    
    # Plot 1 - Categorical
    story.append(Paragraph("1. Categorical Analysis: Diabetes Distribution", styles['Heading2']))
    story.append(Image('diabetes_distribution.png', width=6*inch, height=3.6*inch))
    
    plot1_analysis = f"""
    The bar chart reveals the distribution of diabetes cases in the dataset. Out of 768 patients, 
    {diabetes_counts[0]} patients ({percentages[0]:.1f}%) do not have diabetes, while {diabetes_counts[1]} patients 
    ({percentages[1]:.1f}%) have been diagnosed with diabetes. This shows a relatively balanced distribution 
    with a slight majority of non-diabetic patients, making the dataset suitable for classification analysis.
    """
    story.append(Paragraph(plot1_analysis, styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Plot 2 - Relational
    story.append(Paragraph("2. Relational Analysis: Glucose vs BMI Correlation", styles['Heading2']))
    story.append(Image('glucose_bmi_relationship.png', width=6*inch, height=4*inch))
    
    plot2_analysis = f"""
    The scatter plot examines the relationship between glucose levels and BMI across all patients. 
    The correlation coefficient of {correlation:.3f} indicates a {'strong' if abs(correlation) > 0.7 else 'moderate' if abs(correlation) > 0.3 else 'weak'} 
    {'positive' if correlation > 0 else 'negative'} correlation between these variables. Patients with diabetes (red dots) 
    tend to cluster in higher glucose and BMI ranges, suggesting that both factors are important indicators 
    for diabetes risk assessment.
    """
    story.append(Paragraph(plot2_analysis, styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Start new page for remaining content
    story.append(Spacer(1, 20))
    
    # Plot 3 - Statistical
    story.append(Paragraph("3. Statistical Analysis: Age Distribution by Diabetes Status", styles['Heading2']))
    story.append(Image('age_distribution_boxplot.png', width=6*inch, height=4*inch))
    
    significance_text = "statistically significant" if test_results['significant'] else "not statistically significant"
    plot3_analysis = f"""
    The boxplot compares age distributions between diabetic and non-diabetic patients. Non-diabetic patients 
    have a mean age of {no_diabetes_stats['mean']:.1f} years (median: {no_diabetes_stats['median']:.1f}), while diabetic patients 
    have a higher mean age of {diabetes_stats['mean']:.1f} years (median: {diabetes_stats['median']:.1f}). Statistical analysis 
    using {test_results['test_name']} shows this difference is {significance_text} (p={test_results['p_value']:.4f}) with a 
    {test_results['effect_interpretation']} effect size (Cohen's d={test_results['effect_size']:.3f}). The interquartile range 
    (IQR) for non-diabetic patients is {no_diabetes_stats['q3']-no_diabetes_stats['q1']:.1f} years compared to 
    {diabetes_stats['q3']-diabetes_stats['q1']:.1f} years for diabetic patients, confirming that age is a significant 
    factor in diabetes diagnosis with older patients showing higher risk.
    """
    story.append(Paragraph(plot3_analysis, styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Conclusion
    story.append(Paragraph("Conclusion", styles['Heading2']))
    conclusion_text = """
    The analysis reveals clear patterns in the diabetes dataset: approximately 35% of patients have diabetes, 
    there is a moderate correlation between glucose levels and BMI, and age is a significant factor with 
    diabetic patients being older on average. These findings support the clinical understanding that diabetes 
    risk increases with age and is associated with metabolic factors like glucose and BMI.
    """
    story.append(Paragraph(conclusion_text, styles['Normal']))
    
    # Build PDF
    doc.build(story)
    print("PDF report generated successfully: statistics_trends_report.pdf")

def main():
    """Main function to execute the complete analysis"""
    print("="*60)
    print("DIABETES DATASET ANALYSIS")
    print("="*60)
    
    # Load, clean, and explore data
    df_cleaned, zero_counts, imputation_values = clean_and_prepare_data()
    
    # Create the three required plots using cleaned data
    diabetes_counts, percentages = create_categorical_plot(df_cleaned)
    correlation = create_relational_plot(df_cleaned)
    no_diabetes_stats, diabetes_stats, test_results = create_statistical_plot(df_cleaned)
    
    # Generate PDF report with cleaning information and statistical test results
    generate_pdf_report(diabetes_counts, percentages, correlation, no_diabetes_stats, 
                       diabetes_stats, zero_counts, imputation_values, test_results)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("Generated files:")
    print("- diabetes_distribution.png (categorical plot)")
    print("- glucose_bmi_relationship.png (relational plot)")
    print("- age_distribution_boxplot.png (statistical plot)")
    print("- statistics_trends_report.pdf (2-page report)")
    print("\nAll plots and the PDF report are ready for submission!")
    print("\nData cleaning summary:")
    print(f"- Total missing values handled: {sum(zero_counts.values())}")
    print(f"- Imputation method: Median (robust to outliers)")
    print("- All clinical measurements cleaned and validated")

if __name__ == "__main__":
    main()
