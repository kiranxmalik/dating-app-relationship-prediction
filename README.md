# From Swipe to Relationship

## Data Science Project

This project investigates whether profile, usage and engagement characteristics can meaningfully predict relationship formation within an online-dating behaviour dataset.

The analysis was completed as part of my Level 6 Data Scientist Apprenticeship and demonstrates an end-to-end data science workflow covering data preparation, exploratory data analysis, statistical testing, predictive modelling and data visualisation.

## Research Question

**To what extent can profile and behavioural characteristics predict relationship formation within online-dating behaviour data?**

## Dataset

The project uses the publicly available **Dating App Behavior Dataset 2025** from Kaggle.

- **50,000** observations
- **19** original variables
- Profile, demographic, usage and engagement characteristics
- **10** original dating-app outcome categories
- **4,863** observations labelled `Relationship Formed`
- Relationship formation rate: **9.73%**
- Licence: **CC0 Public Domain**

The source dataset is described by its publisher as simulated data. Accordingly, this project focuses on demonstrating the analytical methodology and interpreting patterns within the available dataset rather than making causal claims about real-world relationship formation.

## Tools & Technologies

- Microsoft Power BI
- Power Query
- Microsoft Excel
- Python
- pandas
- SciPy
- scikit-learn
- GitHub
  
## Data Preparation

The raw dataset was prepared in Power Query before exploratory and predictive analysis.

Key preparation steps included:

- Validating data types across the 19 source fields
- Profiling the complete 50,000-record dataset for missing values and data quality
- Trimming and cleaning categorical text fields
- Validating duplicate records before analysis
- Creating `RelationshipFormed` as the binary modelling target
- Creating `RelationshipOutcome` for stakeholder-facing reporting
- Engineering `InterestCount` from the original multi-value interest field

### Data Quality Validation

### Power Query Transformation Evidence

Power Query was used to prepare and validate the dataset before analysis.

The transformation workflow included:

- Data-type validation and conversion
- Trimming and cleaning categorical text fields
- Creating the binary relationship-formation target
- Creating a relationship-outcome category for reporting
- Engineering an interest-count feature from the original interest tags
- Reviewing column-quality indicators for missing values and errors

The screenshot below demonstrates the Applied Steps, data profiling and feature-engineering workflow.

![Power Query transformation steps](images/04-power-query-transformations.png)

**Key learning:** Data preparation requires validating the impact of transformations to ensure that useful observations are not unintentionally removed or altered.

## Data & Model Limitations

The dataset records a single relationship outcome and provides limited information on the sequence and timing of user interactions. This restricts analysis of how users progress through stages such as matching, conversation, dating and relationship formation.

The predictive models also demonstrated limited discriminatory performance, with ROC-AUC remaining close to random classification. Findings should therefore be interpreted as exploratory associations within the available data rather than causal evidence of what determines relationship success.

## Exploratory Data Analysis

Exploratory analysis examined the distribution of dating-app outcomes and compared profile, usage and engagement characteristics between observations where a relationship formed and all other outcomes.

Of the 50,000 observations:

- **4,863** resulted in `Relationship Formed`
- **45,137** resulted in other outcomes
- Relationship formation represented **9.73%** of the dataset
- The majority class represented **90.27%**

The class imbalance was important for the modelling stage because a model predicting the majority outcome for every observation could achieve high overall accuracy while failing to identify relationship formation.

### Dating-App Outcome Overview

![Dating App Outcome Overview](images/outcome-overview.png.png)

**Key finding:** Relationship formation represented a relatively small proportion of the available outcomes, so subsequent model evaluation prioritised minority-class performance rather than overall accuracy alone.

Future analysis would benefit from longitudinal outcome data, richer interaction sequences, clearly defined observation and prediction windows, and validation using appropriately governed real-world data.

### Profile & Behaviour Analysis

Exploratory analysis examined whether profile characteristics, app usage and engagement measures differed between observations where a relationship formed and those where it did not.

The analysis indicated limited separation between the two outcome groups, suggesting that the available characteristics had weak individual discriminatory value.

![Profile and Behaviour Analysis](images/02-profile-behaviour-eda.png)

**Key finding:** The descriptive patterns did not provide strong evidence that the examined profile and behavioural characteristics could reliably distinguish relationship formation outcomes.

## Statistical Analysis

Statistical testing was conducted to investigate whether selected behavioural characteristics differed significantly between observations where a relationship formed and those where it did not.

Welch's independent-samples t-tests were used to compare group means, while Cohen's d was calculated to assess the practical magnitude of observed differences.

### Statistical Test Results

| Variable | p-value | Cohen's d | Interpretation |
|----------|---------|-----------|----------------|
| App usage time | 0.444 | -0.012 | No statistically significant difference; negligible effect |
| Likes received | 0.476 | 0.011 | No statistically significant difference; negligible effect |

### Key Findings

- Neither variable demonstrated a statistically significant difference between the two relationship outcome groups at the 5% significance level.
- Cohen's d values were close to zero, indicating negligible practical differences.
- The findings suggested that these individual behavioural measures offered limited discriminatory information for predicting relationship formation.

These results informed the subsequent predictive modelling stage, where multiple characteristics were evaluated together rather than relying on individual variables.


## Predictive Modelling

Logistic Regression was used to investigate whether profile, usage and engagement characteristics could collectively predict relationship formation.

The dataset was divided into training and testing subsets, and model performance was assessed using precision, recall, F1-score and ROC-AUC.

Given that only 9.73% of observations represented relationship formation, a class-weighted Logistic Regression model was evaluated to address class imbalance.

### Model Performance

| Metric | Class-Weighted Logistic Regression |
|--------|------------------------------------|
| Precision | 10.0% |
| Recall | 51.6% |
| F1-score | 0.167 |
| ROC-AUC | 0.507 |

### Key Findings

- The model identified approximately 51.6% of relationship-formation outcomes.
- Precision remained low at 10.0%, indicating that most positive predictions were incorrect.
- ROC-AUC of 0.507 indicated discrimination only marginally above random classification.
- Class weighting improved sensitivity to the minority outcome but did not establish reliable predictive performance.

### Overall Conclusion

The available profile, usage and engagement characteristics did not provide sufficient discriminatory information to reliably predict relationship formation.

The analysis demonstrates the importance of evaluating predictive models using appropriate metrics rather than relying on overall accuracy, particularly when the outcome classes are imbalanced.

### Model Evaluation & Conclusion Dashboard

![Model Evaluation and Conclusion](images/03-model-conclusion.png)

## Model Reproducibility & Validation

An independently reconstructed Logistic Regression model was developed using Python and scikit-learn to validate the analytical conclusions.

The validation model uses an 80/20 stratified train/test split, numerical standardisation, categorical encoding and balanced class weights.

### Reproduced Model Performance

| Metric | Validation Result |
|--------|-------------------|
| Precision | 9.52% |
| Recall | 47.69% |
| F1-score | 0.1587 |
| ROC-AUC | 0.4884 |
| PR-AUC | 0.0954 |

The reproduced model showed similarly weak predictive discrimination to the original dashboard results. Differences in exact metrics reflect differences in modelling configuration, including feature selection and train/test settings.

### Reproducible Python Script

[View Logistic Regression validation script](dating_app_logistic_regression.py)

The script contains the data preparation, model training and evaluation steps used for this independent validation.

**Note:** This is a reconstructed validation model, not the original Copilot-assisted modelling code.

