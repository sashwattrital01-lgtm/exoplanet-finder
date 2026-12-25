# Decision memo

## User

An astronomical survey engineer could use this prototype to triage a short list of candidate targets for human review.

## Decision

At the validation-selected threshold, route higher-scoring targets to review and lower-scoring targets to the general queue. This is an aid to ordering, not an automated discovery decision.

## Evidence

The benchmark uses real Kepler light curves and a fixed by-target holdout. It reports precision and recall beside ranking metrics and includes an explicit false-positive operating rule.

## Cost assumptions

No labor, telescope, or false-alert costs are invented. The app and report do not claim expected savings or discovered planets.
