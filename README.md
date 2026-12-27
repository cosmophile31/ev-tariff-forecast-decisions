# Forecast-informed EV tariff optimisation (research prototype)

Question: does a better demand forecast give better tariff decisions?



## Data
UrbanEV (Shenzhen), 247 zones, 19 Jun to 18 Jul 2022, averaged to hourly. Test = last 6 days.

## Method
- Forecast: 1-hour-ahead occupancy/capacity; gradient boosting predicts the change from the last hour. Baselines: persistence, same hour yesterday.
- Decision: per hour, an LP picks a price multiplier {0.9, 1.0, 1.1} per zone to reduce occupancy above 85% of capacity, keeping the demand-weighted price about unchanged. Fractional choices are rounded.
- Evaluation: each plan is applied to actual demand under assumed elasticities.
- overflow_cut_% is relative to the excess above 85% with historical prices.

## Finding (results/)
Gradient boosting has the lowest forecast error (MAE 0.0236 vs 0.0289 for persistence), yet persistence gives better decisions (overflow cut 27.1% vs 24.4% at elasticity -0.3).

## Limitations
- Elasticity is assumed, not estimated, so overflow reductions are scenarios, not measured effects.
- 6 test days, one split, no significance test or tuning.
- No demand shifting between zones or hours; adjacency data unused.
- ACN data and emissions are not included.

####The rebuilt pipeline was developed with AI assistance.
