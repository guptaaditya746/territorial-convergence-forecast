# Territorial Convergence forecasting

Private source archive for the Kaggle competition. Run data processing, training and inference on Kaggle resources only. Competition data, predictions, fitted models and experiment artifacts remain on Kaggle.

## Reproduction

The leading public submission is 60468015, scored 0.27058 on December 26, 2026. Public rank and final private rank can change.

1. Run [rolling forecasts version 7](https://www.kaggle.com/code/adi4r86/territorial-cass-rolling-forecasts) with competition data and internet disabled. It creates forecasts.joblib.
2. Attach its version 7 output to [weekly disease trials version 1](https://www.kaggle.com/code/adi4r86/territorial-weekly-disease-trials). Submit weighted.csv from that notebook. The code reconstructs the conservative ensemble from the rolling forecasts.
3. [Ensemble selection version 2](https://www.kaggle.com/code/adi4r86/territorial-rolling-ensemble-selection) documents the prior conservative submission.

Use the exact Kaggle versions, datasets, and notebook settings. The scripts here mirror notebook cells and depend on Kaggle inputs. [Experiment log](https://www.kaggle.com/code/adi4r86/territorial-forecast-experiment-log) tracks validation, submissions, caveats and later trials. Scores and rankings are provisional. The contest uses private final scoring.

## Repository contents

Only source code and this documentation are stored here. Data, predictions, fitted weights and notebook execution outputs remain in Kaggle. Do not commit access tokens or data. Consult competition rules before sharing code or publishing a methodology.
