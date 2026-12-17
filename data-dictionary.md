# Dating App Behaviour Dataset: Data Dictionary

## Dataset Overview

This data dictionary documents the variables used in the Dating App Relationship Prediction project.

- **Source:** Dating App Behavior Dataset 2025 (Kaggle)
- **Source file:** dating_app_behavior_dataset_extended1.csv
- **Observations:** 50,000
- **Original variables:** 25
- **Outcome categories:** 10
- **Target:** Relationship Formed (binary classification)

The dataset contains profile, demographic, behavioural and engagement characteristics alongside recorded dating-app outcomes.

## Original Dataset Variables

| Variable | Data Type | Description |
|----------|-----------|-------------|
| `gender` | Categorical | Gender category recorded in the dataset |
| `sexual_orientation` | Categorical | Sexual orientation category |
| `location_type` | Categorical | Location classification |
| `income_bracket` | Categorical | Income category |
| `education_level` | Categorical | Highest education category |
| `interest_tags` | Text | Comma-separated interests |
| `app_usage_time_min` | Numeric | App usage duration in minutes |
| `app_usage_time_label` | Categorical | Grouped app usage category |
| `swipe_right_ratio` | Numeric | Proportion of right swipes |
| `swipe_right_label` | Categorical | Grouped swipe-right behaviour |
| `likes_received` | Numeric | Number of likes received |
| `mutual_matches` | Numeric | Number of mutual matches |
| `profile_pics_count` | Numeric | Number of profile pictures |
| `bio_length` | Numeric | Profile biography length |
| `message_sent_count` | Numeric | Number of messages sent |
| `emoji_usage_rate` | Numeric | Emoji usage measure |
| `last_active_hour` | Numeric | Hour of last recorded activity |
| `swipe_time_of_day` | Categorical | Time-of-day category for swiping |
| `match_outcome` | Categorical | Recorded dating-app outcome |
| `age` | Numeric | Age value |
| `height_cm` | Numeric | Height in centimetres |
| `weight_kg` | Numeric | Weight in kilograms |
| `zodiac_sign` | Categorical | Zodiac sign category |
| `body_type` | Categorical | Body type category |
| `relationship_intent` | Categorical | Stated relationship intention |

## Derived Variables

The following variables were created during data preparation.

| Variable | Data Type | Description |
|----------|-----------|-------------|
| `RelationshipFormed` | Binary | 1 where `match_outcome` is Relationship Formed; otherwise 0 |
| `RelationshipOutcome` | Categorical | Reporting classification distinguishing relationship formation from other outcomes |
| `InterestCount` | Integer | Number of interests derived from the comma-separated `interest_tags` field |

## Target Variable

The predictive modelling task used `RelationshipFormed` as the binary target.

- **Positive class (1):** Relationship Formed
- **Negative class (0):** All other outcomes
- **Positive observations:** 4,863
- **Negative observations:** 45,137
- **Positive-class proportion:** 9.73%

The imbalance between outcome classes informed the use of class-weighted Logistic Regression and evaluation metrics including precision, recall, F1-score, ROC-AUC and PR-AUC.

## Data Preparation

Power Query was used to:

1. Validate source data types.
2. Trim and clean text fields.
3. Review missing values and duplicate records.
4. Create the binary relationship target.
5. Create the reporting outcome category.
6. Derive the interest-count feature.
7. Validate the resulting dataset before analysis.

## Analytical Limitations

The dataset contains a single recorded relationship outcome and limited information about the timing and sequence of user interactions.

Consequently, the analysis identifies associations within the available observations rather than causal relationships.

The modelling results also demonstrated limited predictive discrimination, highlighting the need for richer longitudinal data and independent validation before considering operational use.
