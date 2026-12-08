# PopulationSim
# See full license in LICENSE.txt.

import numpy as np
from populationsim.integerizing.constants import (
    STATUS_OPTIMAL,
    STATUS_FEASIBLE,
    STATUS_SUCCESS,
)


SOLVERS = ("CBC", "HIGHS")


def solver_options(solver_name="CBC", mip_abs_gap=None, use_cvxpy=False):
    """Check the integerizer solver settings and return them as keyword arguments.

    Parameters
    ----------
    solver_name : str
        INTEGERIZER_SOLVER: CBC (the default) or HIGHS.
    mip_abs_gap : float or None
        INTEGERIZER_MIP_ABS_GAP, the absolute MIP gap at which HiGHS stops.
        Only HiGHS accepts it.
    use_cvxpy : bool
        USE_CVXPY. The solver settings apply to the OR-Tools integerizers only.

    Returns
    -------
    dict
        solver_name and mip_abs_gap for np_integerizer_ortools and
        np_simul_integerizer_ortools.
    """
    solver_name = str(solver_name).upper()
    if solver_name not in SOLVERS:
        raise ValueError(
            f"INTEGERIZER_SOLVER must be one of {', '.join(SOLVERS)}, not {solver_name}"
        )
    if use_cvxpy and (solver_name != "CBC" or mip_abs_gap is not None):
        raise ValueError(
            "INTEGERIZER_SOLVER and INTEGERIZER_MIP_ABS_GAP apply to the OR-Tools "
            "integerizers only; set USE_CVXPY: False to use them"
        )
    if mip_abs_gap is not None and solver_name != "HIGHS":
        raise ValueError(
            "INTEGERIZER_MIP_ABS_GAP requires INTEGERIZER_SOLVER: HIGHS; "
            "OR-Tools does not pass a gap to CBC"
        )
    if mip_abs_gap is not None and float(mip_abs_gap) < 0:
        raise ValueError("INTEGERIZER_MIP_ABS_GAP must be zero or positive")
    return {
        "solver_name": solver_name,
        "mip_abs_gap": None if mip_abs_gap is None else float(mip_abs_gap),
    }


def _solve(solver, timeout_in_seconds, solver_name="CBC", mip_abs_gap=None):
    """Solve the model held in an OR-Tools solver.

    CBC solves it in place. HIGHS passes the same model to HiGHS (highspy).

    Returns
    -------
    result_status : int
        An OR-Tools pywraplp result status.
    values : numpy.ndarray or None
        For HIGHS, variable values by variable index. None for CBC, whose
        values are read from the variables.
    """
    if solver_name == "HIGHS":
        return _solve_with_highs(solver, timeout_in_seconds, mip_abs_gap)
    solver.set_time_limit(timeout_in_seconds * 1000)
    return solver.Solve(), None


def _variable_value(variable, values):
    """Value of an OR-Tools variable from a CBC solve (values is None) or a HiGHS solve."""
    if values is None:
        return variable.solution_value()
    return values[variable.index()]


def _solve_with_highs(solver, timeout_in_seconds, mip_abs_gap=None):
    """Solve the model held in an OR-Tools solver with HiGHS.

    Returns
    -------
    result_status : int
        OPTIMAL when HiGHS finished (within mip_abs_gap, if set), FEASIBLE when it
        stopped at the time limit with an answer, INFEASIBLE, or NOT_SOLVED.
    values : numpy.ndarray
        Variable values by variable index.
    """
    import highspy
    from ortools.linear_solver import linear_solver_pb2, pywraplp

    model = linear_solver_pb2.MPModelProto()
    solver.ExportModelToProto(model)

    lp = highspy.HighsLp()
    lp.num_col_ = len(model.variable)
    lp.num_row_ = len(model.constraint)
    lp.col_cost_ = np.array([v.objective_coefficient for v in model.variable])
    lp.col_lower_ = np.array([v.lower_bound for v in model.variable])
    lp.col_upper_ = np.array([v.upper_bound for v in model.variable])
    if any(v.is_integer for v in model.variable):
        lp.integrality_ = [
            (
                highspy.HighsVarType.kInteger
                if v.is_integer
                else highspy.HighsVarType.kContinuous
            )
            for v in model.variable
        ]
    lp.row_lower_ = np.array([c.lower_bound for c in model.constraint])
    lp.row_upper_ = np.array([c.upper_bound for c in model.constraint])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.num_col_ = lp.num_col_
    lp.a_matrix_.num_row_ = lp.num_row_
    lp.a_matrix_.start_ = np.cumsum([0] + [len(c.var_index) for c in model.constraint])
    lp.a_matrix_.index_ = np.array(
        [i for c in model.constraint for i in c.var_index], dtype=np.int32
    )
    lp.a_matrix_.value_ = np.array([a for c in model.constraint for a in c.coefficient])
    lp.sense_ = (
        highspy.ObjSense.kMaximize if model.maximize else highspy.ObjSense.kMinimize
    )
    lp.offset_ = model.objective_offset

    highs = highspy.Highs()
    highs.setOptionValue("time_limit", float(timeout_in_seconds))
    if mip_abs_gap is not None:
        highs.setOptionValue("mip_abs_gap", float(mip_abs_gap))
    highs.passModel(lp)
    highs.run()

    model_status = highs.getModelStatus()
    has_answer = highs.getInfo().primal_solution_status == 2  # feasible
    if model_status == highspy.HighsModelStatus.kOptimal:
        result_status = pywraplp.Solver.OPTIMAL
    elif model_status == highspy.HighsModelStatus.kInfeasible:
        result_status = pywraplp.Solver.INFEASIBLE
    elif has_answer:
        result_status = pywraplp.Solver.FEASIBLE
    else:
        result_status = pywraplp.Solver.NOT_SOLVED
    values = np.asarray(highs.getSolution().col_value, dtype=np.float64)
    return result_status, values


def np_integerizer_ortools(
    incidence,
    resid_weights,
    log_resid_weights,
    control_importance_weights,
    total_hh_control_index,
    lp_right_hand_side,
    relax_ge_upper_bound,
    hh_constraint_ge_bound,
    timeout_in_seconds,
    solver_name="CBC",
    mip_abs_gap=None,
):
    """
    ortools single-integerizer function taking numpy data types and conforming to a
    standard function signature that allows it to be swapped interchangeably with alternate
    LP implementations.


    Parameters
    ----------
    incidence : numpy.ndarray(control_count, sample_count) float
    resid_weights : numpy.ndarray(sample_count,) float
    log_resid_weights : numpy.ndarray(sample_count,) float
    control_importance_weights : numpy.ndarray(control_count,) float
    total_hh_control_index : int
    lp_right_hand_side : numpy.ndarray(control_count,) float
    relax_ge_upper_bound : numpy.ndarray(control_count,) float
    hh_constraint_ge_bound : numpy.ndarray(control_count,) float
    timeout_in_seconds : int
    solver_name : str
        CBC (default) or HIGHS; see solver_options.
    mip_abs_gap : float or None
        Absolute MIP gap for HIGHS.

    Returns
    -------
    resid_weights_out : numpy.ndarray(sample_count,)
    status_text : str
    """

    from ortools.linear_solver import pywraplp

    STATUS_TEXT = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }

    control_count, sample_count = incidence.shape

    # - Instantiate a mixed-integer solver
    solver = pywraplp.Solver(
        "IntegerizeCbc", pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING
    )

    # Safe variable construction
    x = [None] * sample_count
    relax_le = [None] * control_count
    relax_ge = [None] * control_count
    hh_constraint_le = [None] * control_count
    hh_constraint_ge = [None] * control_count

    # - Create binary integer variables
    for hh in range(0, sample_count):
        # max_x == 0.0 if float_weights is an int, otherwise 1.0
        max_x = 1.0 - (resid_weights[hh] == 0.0)
        x[hh] = solver.NumVar(0.0, max_x, "x_" + str(hh))

    # - Create positive continuous constraint relaxation variables
    for c in range(0, control_count):
        # no relaxation for total households control
        if c != total_hh_control_index:
            relax_le[c] = solver.NumVar(
                0.0, lp_right_hand_side[c], "relax_le_" + str(c)
            )
            relax_ge[c] = solver.NumVar(
                0.0, relax_ge_upper_bound[c], "relax_ge_" + str(c)
            )

    # - Set objective function coefficients
    # use negative for objective and positive for relaxation penalties since solver is minimizing
    # objective = solver.Objective()
    # for hh in range(sample_count):
    #     objective.SetCoefficient(x[hh], -1.0 * log_resid_weights[hh])
    # for c in range(control_count):
    #     if c != total_hh_control_index:
    #         objective.SetCoefficient(relax_le[c], control_importance_weights[c])
    #         objective.SetCoefficient(relax_ge[c], control_importance_weights[c])

    epsilon = 1e-6  # Tiny weight tweak to break symmetry in non-unique cases
    z = (
        solver.Sum(
            x[hh] * (log_resid_weights[hh] + epsilon * hh)  # forces unique preference
            for hh in range(sample_count)
        )
        - solver.Sum(
            relax_le[c] * control_importance_weights[c]
            for c in range(control_count)
            if c != total_hh_control_index
        )
        - solver.Sum(
            relax_ge[c] * control_importance_weights[c]
            for c in range(control_count)
            if c != total_hh_control_index
        )
    )

    # - Set objective function
    objective = solver.Maximize(z)  # noqa: F841

    # - inequality constraints
    for c in range(0, control_count):
        # don't add inequality constraints for total households control
        if c == total_hh_control_index:
            continue
        # add the lower bound relaxation inequality constraint
        hh_constraint_le[c] = solver.Constraint(0, lp_right_hand_side[c])
        for hh in range(0, sample_count):
            hh_constraint_le[c].SetCoefficient(x[hh], incidence[c, hh])
            hh_constraint_le[c].SetCoefficient(relax_le[c], -1.0)

        # add the upper bound relaxation inequality constraint
        hh_constraint_ge[c] = solver.Constraint(
            lp_right_hand_side[c], hh_constraint_ge_bound[c]
        )
        for hh in range(0, sample_count):
            hh_constraint_ge[c].SetCoefficient(x[hh], incidence[c, hh])
            hh_constraint_ge[c].SetCoefficient(relax_ge[c], 1.0)

    # using Add and Sum is easier to read but a lot slower
    # for c in range(control_count):
    #     if c == total_hh_control_index:
    #         continue
    #     solver.Add(solver.Sum(x[hh]*incidence[c, hh] for hh in range(sample_count)) - relax_le[c]
    #                >= 0)
    #     solver.Add(solver.Sum(x[hh]*incidence[c, hh] for hh in range(sample_count)) - relax_le[c]
    #                <= lp_right_hand_side[c])
    #     solver.Add(solver.Sum(x[hh]*incidence[c, hh] for hh in range(sample_count)) + relax_ge[c]
    #                >= lp_right_hand_side[c])
    #     solver.Add(solver.Sum(x[hh]*incidence[c, hh] for hh in range(sample_count)) + relax_ge[c]
    #                <= hh_constraint_ge_bound[c])

    # - equality constraint for the total households control
    total_hh_constraint = lp_right_hand_side[total_hh_control_index]
    constraint_eq = solver.Constraint(total_hh_constraint, total_hh_constraint)
    for hh in range(0, sample_count):
        constraint_eq.SetCoefficient(x[hh], 1.0)

    solver.EnableOutput()

    result_status, values = _solve(solver, timeout_in_seconds, solver_name, mip_abs_gap)

    status_text = STATUS_TEXT[result_status]

    if status_text in STATUS_SUCCESS:
        resid_weights_out = np.asanyarray(
            [_variable_value(v, values) for v in x]
        ).astype(np.float64)
    else:
        resid_weights_out = resid_weights

    return resid_weights_out, status_text


def np_simul_integerizer_ortools(
    sub_int_weights,
    parent_countrol_importance,
    parent_relax_ge_upper_bound,
    sub_control_importance,
    sub_float_weights,
    sub_resid_weights,
    lp_right_hand_side,
    parent_hh_constraint_ge_bound,
    sub_incidence,
    parent_incidence,
    total_hh_right_hand_side,
    relax_ge_upper_bound,
    parent_lp_right_hand_side,
    hh_constraint_ge_bound,
    parent_resid_weights,
    total_hh_sub_control_index,
    total_hh_parent_control_index,
    timeout_in_seconds,
    solver_name="CBC",
    mip_abs_gap=None,
):
    """
    ortools-based siuml-integerizer function taking numpy data types and conforming to a
    standard function signature that allows it to be swapped interchangeably with alternate
    LP implementations.

    Parameters
    ----------
    sub_int_weights : numpy.ndarray(sub_zone_count, sample_count) int
    parent_countrol_importance : numpy.ndarray(parent_control_count,) float
    parent_relax_ge_upper_bound : numpy.ndarray(parent_control_count,) float
    sub_control_importance : numpy.ndarray(sub_control_count,) float
    sub_float_weights : numpy.ndarray(sub_zone_count, sample_count) float
    sub_resid_weights : numpy.ndarray(sub_zone_count, sample_count) float
    lp_right_hand_side : numpy.ndarray(sub_zone_count, sub_control_count) float
    parent_hh_constraint_ge_bound : numpy.ndarray(parent_control_count,) float
    sub_incidence : numpy.ndarray(sample_count, sub_control_count) float
    parent_incidence : numpy.ndarray(sample_count, parent_control_count) float
    total_hh_right_hand_side : numpy.ndarray(sub_zone_count,) float
    relax_ge_upper_bound : numpy.ndarray(sub_zone_count, sub_control_count) float
    parent_lp_right_hand_side : numpy.ndarray(parent_control_count,) float
    hh_constraint_ge_bound : numpy.ndarray(sub_zone_count, sub_control_count) float
    parent_resid_weights : numpy.ndarray(sample_count,) float
    total_hh_sub_control_index : int
    total_hh_parent_control_index : int
    timeout_in_seconds : int
    solver_name : str
        CBC (default) or HIGHS; see solver_options.
    mip_abs_gap : float or None
        Absolute MIP gap for HIGHS.

    Returns
    -------
    resid_weights_out : numpy.ndarray of float
        residual weights in range [0..1] as solved,
        or, in case of failure, sub_resid_weights unchanged
    status_text : string
        STATUS_OPTIMAL, STATUS_FEASIBLE in case of success, or a solver-specific failure status
    """

    from ortools.linear_solver import pywraplp

    STATUS_TEXT = {
        pywraplp.Solver.OPTIMAL: STATUS_OPTIMAL,
        pywraplp.Solver.FEASIBLE: STATUS_FEASIBLE,
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }

    sample_count, sub_control_count = sub_incidence.shape
    _, parent_control_count = parent_incidence.shape
    sub_zone_count, _ = sub_float_weights.shape

    # setting indexes to -1 prevents creation of hh_controls relaxation variables
    # setting hh_control importance to zero eliminates them from the objective function
    # the latter approach is used by the cvx version
    # total_hh_sub_control_index = -1
    sub_control_importance[total_hh_sub_control_index] = 0

    # FIXME total_hh_parent_control_index should not exist???
    if total_hh_parent_control_index > 0:
        parent_countrol_importance[total_hh_parent_control_index] = 0

    # - Instantiate a mixed-integer solver
    solver = pywraplp.Solver(
        "SimulIntegerizeCbc", pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING
    )
    solver.EnableOutput()
    solver.set_time_limit(timeout_in_seconds * 1000)

    # x_max is 1.0 unless resid_weights is zero, in which case constrain x to 0.0
    x_max = (~(sub_float_weights == sub_int_weights)).astype(float)

    # - Create resid weight variables
    x = {}
    for z in range(sub_zone_count):
        for hh in range(sample_count):
            x[z, hh] = solver.NumVar(0.0, x_max[z, hh], "x[%s,%s]" % (z, hh))

    # - Create positive continuous constraint relaxation variables
    relax_le = {}
    relax_ge = {}
    for z in range(sub_zone_count):
        for c in range(sub_control_count):
            # no relaxation for total households control
            if c == total_hh_sub_control_index:
                continue
            relax_le[z, c] = solver.NumVar(
                0.0, lp_right_hand_side[z, c], "relax_le[%s,%s]" % (z, c)
            )
            relax_ge[z, c] = solver.NumVar(
                0.0, relax_ge_upper_bound[z, c], "relax_ge[%s,%s]" % (z, c)
            )

    parent_relax_le = {}
    parent_relax_ge = {}
    for c in range(parent_control_count):
        parent_relax_le[c] = solver.NumVar(
            0.0, parent_lp_right_hand_side[c], "parent_relax_le[%s]" % c
        )
        parent_relax_ge[c] = solver.NumVar(
            0.0, parent_relax_ge_upper_bound[c], "parent_relax_ge[%s]" % c
        )

    LOG_OVERFLOW = -725
    log_resid_weights = np.log(np.maximum(sub_resid_weights, np.exp(LOG_OVERFLOW)))
    assert not np.isnan(log_resid_weights).any()

    log_parent_resid_weights = np.log(
        np.maximum(parent_resid_weights, np.exp(LOG_OVERFLOW))
    )
    assert not np.isnan(log_parent_resid_weights).any()

    # - Set objective function coefficients
    z = (
        solver.Sum(
            x[z, hh] * log_resid_weights[z, hh]
            for z in range(sub_zone_count)
            for hh in range(sample_count)
        )
        + solver.Sum(
            x[z, hh] * log_parent_resid_weights[hh]
            for hh in range(sample_count)
            for z in range(sub_zone_count)
        )
        - solver.Sum(
            relax_le[z, c] * sub_control_importance[c]
            for z in range(sub_zone_count)
            for c in range(sub_control_count)
            if c != total_hh_sub_control_index
        )
        - solver.Sum(
            relax_ge[z, c] * sub_control_importance[c]
            for z in range(sub_zone_count)
            for c in range(sub_control_count)
            if c != total_hh_sub_control_index
        )
        - solver.Sum(
            parent_relax_le[c] * parent_countrol_importance[c]
            for c in range(parent_control_count)
        )
        - solver.Sum(
            parent_relax_ge[c] * parent_countrol_importance[c]
            for c in range(parent_control_count)
        )
    )

    # - Set objective function
    objective = solver.Maximize(z)  # noqa: F841

    # - sub inequality constraints
    sub_constraint_ge = {}
    sub_constraint_le = {}
    for z in range(sub_zone_count):
        for c in range(sub_control_count):

            # don't add inequality constraints for total households control
            if c == total_hh_sub_control_index:
                continue

            sub_constraint_le[z, c] = solver.Constraint(0, lp_right_hand_side[z, c])
            for hh in range(sample_count):
                sub_constraint_le[z, c].SetCoefficient(x[z, hh], sub_incidence[hh, c])
                sub_constraint_le[z, c].SetCoefficient(relax_le[z, c], -1.0)

            sub_constraint_ge[z, c] = solver.Constraint(
                lp_right_hand_side[z, c], hh_constraint_ge_bound[z, c]
            )
            for hh in range(sample_count):
                sub_constraint_ge[z, c].SetCoefficient(x[z, hh], sub_incidence[hh, c])
                sub_constraint_ge[z, c].SetCoefficient(relax_ge[z, c], 1.0)

    # - equality constraint for the total households control
    constraint_eq = {}
    for z in range(sub_zone_count):
        total_hh_constraint = total_hh_right_hand_side[z]

        constraint_eq[z] = solver.Constraint(total_hh_constraint, total_hh_constraint)
        for hh in range(sample_count):
            constraint_eq[z].SetCoefficient(x[z, hh], 1.0)

    # - sub inequality constraints
    parent_constraint_le = {}
    parent_constraint_ge = {}
    for c in range(parent_control_count):

        if c == total_hh_parent_control_index:
            continue

        parent_constraint_le[c] = solver.Constraint(0, parent_lp_right_hand_side[c])
        parent_constraint_ge[c] = solver.Constraint(
            parent_lp_right_hand_side[c], parent_hh_constraint_ge_bound[c]
        )

        for z in range(sub_zone_count):
            for hh in range(sample_count):
                parent_constraint_le[c].SetCoefficient(
                    x[z, hh], parent_incidence[hh, c]
                )
                parent_constraint_le[c].SetCoefficient(parent_relax_le[c], -1.0)

                parent_constraint_ge[c].SetCoefficient(
                    x[z, hh], parent_incidence[hh, c]
                )
                parent_constraint_ge[c].SetCoefficient(parent_relax_ge[c], 1.0)

    result_status, values = _solve(solver, timeout_in_seconds, solver_name, mip_abs_gap)

    status_text = STATUS_TEXT[result_status]

    if status_text in STATUS_SUCCESS:
        resid_weights_out = np.zeros(sub_resid_weights.shape)

        for z in range(sub_zone_count):
            for hh in range(sample_count):
                resid_weights_out[z, hh] = _variable_value(x[z, hh], values)

        resid_weights_out = resid_weights_out.astype(np.float64)
    else:
        resid_weights_out = sub_resid_weights

    return resid_weights_out, status_text
