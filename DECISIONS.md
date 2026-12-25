## Decisions:
- Target `is_severe`: The data has no exposure or claim clounts, so a pricing model cannot be achieved. Using total casualty counts as the target is dependant on how many people are involved in an accident, so I instead predict whether a crash leaves someone dead or seriously injured
- Towaway crashes kept: These crashes have nobody hurt. Excluding them turns the question into "Given a crash with an injury, is the crash severe?"
- 2020 excluded: This year has only 167 observations which is significantly lower than the other years. It may be because it records only a half year or crash frequency in 2020 was affected by the COVID pandemic. As a result, it is excluded
- GLM and LightGBM: The GLM is simple, interpretable and familiar in actuarial work. LightGBM can better pick up high-order feature interactions and non-linear relationships. Comparing them shows whether the extra complexity is worth it.
- Log loss and AUC: These two metrics were chosen to capture different aspects of the model's predictive performance. Log loss scores the probabilities themselves. AUC shows how well severe crashes are ranked above others, but ignores whether the probabilities are too high or low.
- Forward chaining: Forward chaining is where each model trains on earlier years as the training set and predicts a later one, mirroring how modelling is done in reality. K-fold cross validation would shuffle the folds randomly and mix future years into training, hiding the change in severe rate.
- No tuning:
- 2025 used once: This year was the held out test set