# Task-04: Social Media Sentiment Analysis

## Data
71,312 training tweets after removing blanks and exact duplicates, 1,000 validation tweets, 32 topics/brands.

## Overall sentiment
- Positive: 27.5%
- Neutral: 24.7%
- Negative: 30.3%
- Irrelevant: 17.5%

## Most positive (net sentiment)
- AssassinsCreed: +47.2 points
- RedDeadRedemption(RDR): +27.6 points
- Borderlands: +25.4 points
- Cyberpunk2077: +25.0 points
- PlayStation5(PS5): +21.5 points

## Most negative (net sentiment)
- MaddenNFL: -55.8 points
- NBA2K: -45.3 points
- FIFA: -29.2 points
- TomClancysRainbowSix: -26.7 points
- johnson&johnson: -24.6 points

## Model: TF-IDF + logistic regression
- Strict test accuracy (validation tweet groups removed from training): 61.4%
- Majority-class baseline: 26.6%
- Accuracy when trained on the full training file: 99.0%. This is inflated, because 71.8% of validation tweets also appear in the training file.

```
              precision    recall  f1-score   support

    Positive       0.62      0.73      0.67       277
     Neutral       0.68      0.54      0.61       285
    Negative       0.60      0.73      0.66       266
  Irrelevant       0.51      0.36      0.42       172

    accuracy                           0.61      1000
   macro avg       0.60      0.59      0.59      1000
weighted avg       0.61      0.61      0.61      1000
```

## Limitations
The labels and tweets describe this dataset only, not current public opinion. Text cleaning keeps English letters only, and sarcasm is hard for this kind of model.

