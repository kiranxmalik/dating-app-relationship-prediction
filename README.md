# From Swipe to Relationship

## Data Science Project

This project investigates whether profile, usage and engagement characteristics can meaningfully predict relationship formation within a synthetic online-dating dataset.

The analysis was completed as part of my Level 6 Data Scientist Apprenticeship and demonstrates an end-to-end data science workflow covering data preparation, exploratory data analysis, statistical testing, predictive modelling and data visualisation.

## Research Question

**To what extent can profile and behavioural characteristics predict relationship formation within simulated online-dating data?**

## Dataset

The project uses the publicly available **Dating App Behavior Dataset 2025** from Kaggle.

- **50,000** synthetic observations
- **19** original variables
- Profile, demographic, usage and engagement characteristics
- **10** original dating-app outcome categories
- **4,863** observations labelled `Relationship Formed`
- Relationship formation rate: **9.73%**
- Licence: **CC0 Public Domain**

The dataset is synthetic, so findings from this project should not be interpreted as evidence about real dating-app users or real-world relationship success.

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

During preparation, an initial duplicate-removal transformation reduced the dataset from 50,000 to 6,573 records because duplicate detection had been applied across selected attributes rather than complete records.

The transformation was investigated and removed, restoring all 50,000 valid observations before analysis. This demonstrated the importance of validating the effect of each transformation rather than assuming that standard cleaning operations improve data quality.
