# NSW Road Crash Risk & Severity Pricing Engine

Actuarial & ML crash severity modeling pipeline using Transport for NSW Data. The aim of this project is to predict whether a crash is severe, given the crash characteristics. A crash is severe when it results in a death or major injury.

## Observations
- Both models beat the baseline every year.
- LightGBM's lead is small but consistent.
- AUC is about 0.74 for both.
- Both underpredict as the severe rate rises. The cause has yet to be determined
- The calibration plot follows the diagonal closely, a little above it.

## Limitations
- Only police-reported crashes, so no crash frequency.
- Severity means injury, not claim cost.
- Crash type and vehicles are only known after a crash.
- The GLM is penalised.
- The results show association, not cause.
