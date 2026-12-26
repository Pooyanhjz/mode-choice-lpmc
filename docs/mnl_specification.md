# MNL specification (v1.1)

Base multinomial logit model for LPMC travel mode choice, estimated with
Biogeme on survey years 1-2 and evaluated on survey year 3. Column names and
units are those in `docs/data_dictionary.md`.

## Choice set and availability
- Four alternatives: 1 walk, 2 cycle, 3 public transport, 4 drive.
- All four are available for every trip. A licence- or car-based rule was
  checked and rejected on the real data: 8,322 drive trips were made by
  travellers without a driving licence, and 1,795 by members of households
  without a car. "Drive" therefore includes car passengers.

## Utility functions
Walk is the base alternative (constant fixed at 0). Times are in hours, costs
in GBP. Time coefficients are specific to each mode; the cost coefficient is
generic, so that each mode gets its own value of time.

| Mode | Constant | Time | Cost |
|---|---|---|---|
| walk | 0 (base) | `b_time_walk * dur_walking` | none |
| cycle | `asc_cycle` | `b_time_cycle * dur_cycling` | none |
| public transport | `asc_pt` | `b_pt_access * dur_pt_access` + `b_pt_rail * dur_pt_rail` + `b_pt_bus * dur_pt_bus` + `b_pt_int * dur_pt_int` | `b_cost * cost_transit` |
| drive | `asc_drive` | `b_time_drive * dur_driving` | `b_cost * (cost_driving_fuel + cost_driving_ccharge)` |

## Expected signs (checked by tests)
All time coefficients (`b_time_*`, `b_pt_*`) and `b_cost` are expected to be
negative. The constants have no expected sign.

## Value of time
For a time coefficient `b_t`, the value of time is `b_t / b_cost`, in GBP per
hour, because times are in hours and costs in GBP.

## Left out of v1.1, and why
- `driving_traffic_percent`: its unit is not documented.
- `pt_interchanges`: positive and not significant (p = 0.60), probably
  already captured by `dur_pt_int`.
- Socio-demographics (age, female, car ownership, licence) and trip purpose:
  candidates for v2, as interactions with the constants.

## Known limitations
- Drive mixes drivers and passengers, but its time and cost describe driving
  oneself.
- No weights: the market shares are sample shares, not London population
  shares.
- Train and test years share no households (0 of 5,891 test households), so
  household leakage does not affect the year-3 evaluation.