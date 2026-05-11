# Final Model Limitations

These limitations must be read together with the final metrics before using the models operationally.

## Duplicate complaint text risk

The dataset contains many repeated complaint texts. Grouped splitting reduces direct train/test leakage, but repeated templated language can still make validation scores look stronger than real-world performance.

## Templated dataset risk

The complaints are highly structured and department-specific. Accuracy on messy, multilingual, incomplete, or unusually phrased citizen complaints may be lower than the saved metrics.

## Noisy priority labels

The same complaint text can appear with different priority values, so priority is not treated as a clean supervised target in the final package.

## Urgency is decision support

The urgency score combines sentiment probabilities with hazard-keyword boosts. It is useful for triage support, but it is not a verified emergency detector or a replacement for official review.
