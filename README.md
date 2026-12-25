## Data
NSW Road Crash Data from Transport for NSW (CC BY), police-reported crashes.
92,875 crashes from 2021 to 2025. 2020 was excluded (only 167 rows).

## Method
- Models: penalised logistic regression (GLM) and LightGBM
- Validation: forward chaining on 2022, 2023 and 2024
- Final test: trained on 2021–2024, tested on 2025

## Results (2025 test)
| Model    | Log loss | AUC   | Average predicted |
|----------|----------|-------|-------------------|
| Baseline | 0.572    | 0.5   |                   |
| GLM      | 0.502    | 0.743 | 23.2%             |
| LightGBM | 0.498    | 0.744 | 23.2%             |

Actual severe rate: 25.7%

![Calibration on 2024 validation data](calibration.png)

## Where the models disagree
With 2024 as the validation set, both models gave similar average predictions across crash types and vehicle types, the largest gap being 2.5 points in groups of 100 or more crashes. Neither was consistently closer to the actual rate. Both underpredicted some higher-risk groups. This was particularly obvious in motorcycles (60% actual against about 52% predicted), such that they underpredicted by more than they differed from each other.

## App
![App screenshot](app.png)

## How to run
Put the crash data at `data/raw/crash_data.xlsx`, then:

    pip install -r requirements.txt
    python -m src.evaluate
    python -m src.final_test
    python -m src.save_models
    streamlit run app.py

On older CPUs without SSE4.2, run `pip uninstall pyarrow` after installing.