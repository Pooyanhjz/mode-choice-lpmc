"""Base multinomial logit (MNL) model for LPMC mode choice.

The specification is documented in docs/mnl_specification.md.
"""

from biogeme.biogeme import BIOGEME
from biogeme.database import Database
from biogeme.expressions import Beta, Variable
from biogeme.models import logit, loglogit

WALK, CYCLE, PT, DRIVE = 1, 2, 3, 4


def build_utilities() -> dict:
    """Build the v1.1 MNL utility functions, as in docs/mnl_specification.md.

    Walk is the base alternative and has no constant. Time coefficients are
    mode-specific; ``b_cost`` is generic, shared by public transport and drive.
    Times are in hours and costs in GBP. The function builds expressions only
    and reads no data.

    Returns:
        A dict mapping each alternative code (1 walk, 2 cycle,
        3 public transport, 4 drive) to its utility expression.
    """
    # Alternative-specific constants (walk is the base, fixed at 0).
    asc_cycle = Beta("asc_cycle", 0, None, None, 0)
    asc_pt = Beta("asc_pt", 0, None, None, 0)
    asc_drive = Beta("asc_drive", 0, None, None, 0)

    # Time coefficients, specific to each mode.
    b_time_walk = Beta("b_time_walk", 0, None, None, 0)
    b_time_cycle = Beta("b_time_cycle", 0, None, None, 0)
    b_time_drive = Beta("b_time_drive", 0, None, None, 0)
    b_pt_access = Beta("b_pt_access", 0, None, None, 0)
    b_pt_rail = Beta("b_pt_rail", 0, None, None, 0)
    b_pt_bus = Beta("b_pt_bus", 0, None, None, 0)
    b_pt_int = Beta("b_pt_int", 0, None, None, 0)

    # Generic cost coefficient.
    b_cost = Beta("b_cost", 0, None, None, 0)

    # Data columns.
    dur_walking = Variable("dur_walking")
    dur_cycling = Variable("dur_cycling")
    dur_driving = Variable("dur_driving")
    dur_pt_access = Variable("dur_pt_access")
    dur_pt_rail = Variable("dur_pt_rail")
    dur_pt_bus = Variable("dur_pt_bus")
    dur_pt_int = Variable("dur_pt_int")
    cost_transit = Variable("cost_transit")
    cost_driving_fuel = Variable("cost_driving_fuel")
    cost_driving_ccharge = Variable("cost_driving_ccharge")

    v_walk = b_time_walk * dur_walking
    v_cycle = asc_cycle + b_time_cycle * dur_cycling
    v_pt = (
        asc_pt
        + b_pt_access * dur_pt_access
        + b_pt_rail * dur_pt_rail
        + b_pt_bus * dur_pt_bus
        + b_pt_int * dur_pt_int
        + b_cost * cost_transit
    )
    v_drive = (
        asc_drive
        + b_time_drive * dur_driving
        + b_cost * (cost_driving_fuel + cost_driving_ccharge)
    )

    return {WALK: v_walk, CYCLE: v_cycle, PT: v_pt, DRIVE: v_drive}


def estimate_mnl(train_df, model_name="mnl_v1_1"):
    """Estimate the MNL model using Biogeme.

    Args:
        train_df: Training DataFrame with LPMC data, travel_mode coded 1-4.
        model_name: Name for the Biogeme model (used in output files).

    Returns:
        The Biogeme estimation results.
    """
    utilities = build_utilities()
    database = Database("lpmc_train", train_df)
    availability = {WALK: 1, CYCLE: 1, PT: 1, DRIVE: 1}
    choice = Variable("travel_mode")
    log_probability = loglogit(utilities, availability, choice)
    biogeme_model = BIOGEME(database, log_probability)
    biogeme_model.model_name = model_name
    return biogeme_model.estimate()


def predict_probabilities(test_df, betas):
    """Compute predicted choice probabilities for the test set.

    Args:
        test_df: Test DataFrame with LPMC data.
        betas: Dict from parameter name to value, estimated on the training
            years.

    Returns:
        A DataFrame of predicted probabilities, one row per trip and one column
        per alternative (1 walk, 2 cycle, 3 public transport, 4 drive). Its
        index is the same as test_df's.
    """
    utilities = build_utilities()
    availability = {WALK: 1, CYCLE: 1, PT: 1, DRIVE: 1}
    logit_dict = {str(mode): logit(utilities, availability, mode) for mode in utilities}
    database = Database("lpmc_test", test_df)
    biogeme_model = BIOGEME(database, logit_dict)
    pred = biogeme_model.simulate(the_beta_values=betas)
    pred.columns = pred.columns.astype(int)
    pred.index = test_df.index
    return pred
