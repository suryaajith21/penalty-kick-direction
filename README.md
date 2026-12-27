# Penalty Kick Direction Prediction

Predicts the direction of a soccer penalty kick and the goalkeeper’s movement from a broadcast clip cut just before foot–ball contact. Left and right are defined from the kicker’s perspective.

The system identifies and tracks the two players, estimates pose, and combines kinematic features, a pose-sequence transformer and VideoMAE models trained on player-centered video. A logistic stack combines the model probabilities for each target.

On 1,300 labeled clips in five source-grouped folds, the selected stack recorded **74.1% kick-direction accuracy** and **92.7% goalkeeper-direction accuracy**. The folds were also used for model selection. Kicks down the middle were the hardest class, with only 4 of 181 identified correctly. The original prediction export includes a separate exact-duplicate check for test clips.

## Run

Use Python 3.11+, Bash and a CUDA-capable GPU for the video training stages. Supply the original clips, ground-truth CSV, position annotations, test metadata and export template under `data/`, or set `PK_DATA`.

```sh
python -m pip install -r requirements.txt
bash reproduce.sh all
```

The second command prints the ordered training and inference commands. It starts with [frame sampling](scripts/run_s0.py), which can also generate the source-grouped folds, and ends with [stacking and prediction export](scripts/make_final.py). The trained weights and intermediate predictions are dataset-dependent.

**Authors** · Tatsat Bhatnagar and Rishi Ajith. Developed for NYU Computer Vision (CS-GY 6643).
