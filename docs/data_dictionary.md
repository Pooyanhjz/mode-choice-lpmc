# LPMC data dictionary

Source: `data/raw/lpmc.dat` (tab-separated, 81,086 rows, 32 columns, no missing values).
Definitions and codes come from Table 1 of the LPMC description (Hillel, 2019, `CS_LPMC.pdf`);
types, counts and ranges were checked on the real file. See `DATA.md` for the source and citation.

## Columns

| column | role | type | meaning | unit | notes |
|---|---|---|---|---|---|
| trip_id | ID | int64 | Unique trip identifier | - | 0 to 81,085. A row index: never use it as a feature. |
| household_id | ID | int64 | Unique household identifier | - | 17,616 households. **Grouping key for cross-validation** (trips of one household must stay in the same fold). |
| person_n | ID | int64 | Person within the household | - | |
| trip_n | ID | int64 | Trip within the person | - | |
| travel_mode | outcome | int64 | Chosen mode | code | 1 walk (14,268), 2 cycle (2,405), 3 public transport (28,605), 4 drive (35,808). Imbalanced: cycling is rare. |
| purpose | context | int64 | Trip purpose | code | 1 home-based work, 2 home-based education, 3 home-based other, 4 employers' business, 5 non-home-based other. |
| fueltype | context | int64 | Fuel type of the proposed vehicle for the trip | code | 1 petrol car, 2 diesel car, 3 hybrid car, 4 petrol LGV, 5 diesel LGV, 6 average car. Used for the driving cost. |
| faretype | person | int64 | Rail fare type of the traveller | code | 1 full fare, 2 16+, 3 child, 4 disabled, 5 free. |
| bus_scale | person | float64 | Bus fare scale of the traveller | factor | 0 free, 0.5 half price, 1 full price. |
| survey_year | context | int64 | Survey year | code | 1 = 2012/13, 2 = 2013/14, 3 = 2014/15. **Year-based split:** years 1 and 2 for training, year 3 (26,320 trips) as the test set. |
| travel_year | context | int64 | Calendar year of the trip | year | 2012 to 2015. |
| travel_month | context | int64 | Month of the trip | month | 1 (January) to 12 (December). |
| travel_date | context | int64 | Day of the month | day | 1 to 31. The PDF calls it `travel_day`; the file uses `travel_date`. |
| day_of_week | context | int64 | Day of the week | code | 1 (Monday) to 7 (Sunday). |
| start_time | context | float64 | Trip start time | hours (decimal) | 0 to 24. 16:45 is 16.75. |
| age | person | int64 | Age of the traveller | years | 5 to 99. |
| female | person | int64 | Traveller is female | 0/1 | |
| driving_license | person | int64 | Traveller holds a driving licence | 0/1 | |
| car_ownership | person | int64 | Car ownership of the household | code | 0 no cars, 1 fewer than one car per adult, 2 one or more cars per adult. |
| distance | context | int64 | Straight-line distance origin to destination | metres | 77 to 40,941. |
| dur_walking | alternative-specific | float64 | Predicted walking duration | hours | Exists for every trip, not only walking trips. |
| dur_cycling | alternative-specific | float64 | Predicted cycling duration | hours | |
| dur_pt_access | alternative-specific | float64 | Total access and egress time, public transport | hours | |
| dur_pt_rail | alternative-specific | float64 | Rail in-vehicle time | hours | |
| dur_pt_bus | alternative-specific | float64 | Bus in-vehicle time | hours | The PDF omits the unit; the 0 to 2.15 range fits hours (inferred). |
| dur_pt_int | alternative-specific | float64 | Interchange time | hours | |
| pt_interchanges | alternative-specific | int64 | Number of interchanges on the public transport route | count | 0 to 4. |
| dur_driving | alternative-specific | float64 | Predicted driving duration | hours | |
| cost_transit | alternative-specific | float64 | Estimated public transport cost | GBP | |
| cost_driving_fuel | alternative-specific | float64 | Estimated fuel cost of driving | GBP | |
| cost_driving_ccharge | alternative-specific | float64 | Estimated congestion charge | GBP | |
| driving_traffic_percent | alternative-specific | float64 | Predicted traffic variability on the driving route | not stated | |

## Derived totals (from the PDF)
- Total public transport time = `dur_pt_access + dur_pt_rail + dur_pt_bus + dur_pt_int`.
- Total driving cost = `cost_driving_fuel + cost_driving_ccharge`.

## Modelling notes
- The duration and cost columns exist for all four modes of every trip, not only the chosen one. They describe the choice set, so they are not leakage.
- Trips from the same household look alike, so split by `household_id` when validating.
- `trip_id` is only an index and carries no information.