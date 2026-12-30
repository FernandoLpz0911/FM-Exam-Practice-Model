"""How hard each question type is, so new learners start with the simple ones.

Tier 1: one formula, plug in values.
Tier 2: two steps, or a formula that has to be rearranged first.
Tier 3: several formulas combined, or a derived result.

The review counts that unlock each tier are in engine.config. A question type missing from
this table counts as tier 2.
"""

from __future__ import annotations

ASK_DIFFICULTY: dict[tuple[str, str], int] = {
    ("interest_tvm", "future_value"): 1,
    ("interest_tvm", "present_value"): 1,
    ("interest_tvm", "interest_rate_solve"): 2,
    ("interest_tvm", "periods_solve"): 2,
    ("interest_nominal", "nominal_to_effective"): 1,
    ("interest_nominal", "effective_to_nominal"): 1,
    ("interest_nominal", "equivalent_rate"): 2,
    ("interest_force", "force_from_rate"): 1,
    ("interest_force", "rate_from_force"): 1,
    ("interest_force", "accumulation_continuous"): 1,
    ("interest_discount", "discount_from_interest"): 1,
    ("interest_discount", "interest_from_discount"): 1,
    ("interest_discount", "pv_using_discount"): 2,
    ("annuity_immediate", "pv_annuity_imm"): 1,
    ("annuity_immediate", "fv_annuity_imm"): 1,
    ("annuity_immediate", "payment_from_pv"): 2,
    ("annuity_immediate", "n_from_pv_imm"): 3,
    ("annuity_due", "pv_annuity_due"): 1,
    ("annuity_due", "fv_annuity_due"): 1,
    ("annuity_due", "payment_from_pv_due"): 2,
    ("perpetuity", "pv_perp_imm"): 1,
    ("perpetuity", "pv_perp_due"): 1,
    ("perpetuity", "payment_from_perp_pv"): 1,
    ("deferred_annuity", "pv_deferred_imm"): 2,
    ("deferred_annuity", "pv_deferred_due"): 2,
    ("annuity_varying", "pv_arithmetic_inc"): 2,
    ("annuity_varying", "pv_arithmetic_dec"): 3,
    ("annuity_varying", "pv_geometric"): 3,
    ("loan_amort", "payment_amount"): 1,
    ("loan_amort", "outstanding_prospective"): 2,
    ("loan_amort", "outstanding_retrospective"): 2,
    ("loan_split", "interest_tth_payment"): 2,
    ("loan_split", "principal_tth_payment"): 2,
    ("loan_split", "total_interest_paid"): 1,
    ("sinking_fund", "sinking_fund_deposit"): 1,
    ("sinking_fund", "total_periodic_outlay"): 2,
    ("bond_price", "price_from_yield"): 1,
    ("bond_price", "current_yield"): 2,
    ("bond_price", "yield_approx"): 2,
    ("bond_makeham", "makeham_price"): 2,
    ("bond_makeham", "makeham_modified_coupon_g"): 1,
    ("bond_prem_disc", "premium_discount_amount"): 1,
    ("bond_prem_disc", "book_value_tth"): 2,
    ("macaulay_duration", "macaulay_duration_bond"): 2,
    ("macaulay_duration", "macaulay_perpetuity"): 1,
    ("modified_duration", "modified_duration_from_mac"): 1,
    ("modified_duration", "price_change_approx"): 2,
    ("convexity", "convexity_bond"): 2,
    ("convexity", "second_order_price_approx"): 3,
    ("immunization", "redington_conditions"): 2,
    ("immunization", "full_immunization_weight"): 2,
    ("spot_forward_rates", "implied_forward_rate"): 2,
    ("spot_forward_rates", "pv_using_spot_rates"): 1,
    ("forward_contract", "forward_price_no_dividend"): 1,
    ("forward_contract", "forward_price_with_dividend"): 2,
    ("forward_contract", "forward_payoff"): 1,
    ("option_payoff", "call_payoff"): 1,
    ("option_payoff", "put_payoff"): 1,
    ("option_payoff", "call_profit"): 2,
    ("option_payoff", "put_profit"): 2,
    ("put_call_parity", "find_put_from_call"): 2,
    ("put_call_parity", "find_call_from_put"): 2,
    ("put_call_parity", "arbitrage_check"): 3,
    ("swap_rate", "fixed_swap_rate"): 3,
    ("swap_rate", "fixed_payment"): 1,
}


def max_tier_for_reps(reps: int, tier2_threshold: int, tier3_threshold: int) -> int:
    """Difficulty ceiling based on how many times a concept has been reviewed.

    Learners start capped at tier 1 (single-step formulas) and earn access to
    harder tiers only after enough repetitions to have internalized the basics.
    """
    if reps >= tier3_threshold:
        return 3
    if reps >= tier2_threshold:
        return 2
    return 1


def filter_asks(kind: str, ask_list: list[str], max_tier: int) -> list[str]:
    """Return asks with difficulty <= max_tier. Falls back to full list if none qualify.

    The fallback matters because tier filtering must never leave a concept
    with zero eligible asks: a brand-new concept with only tier-2+ asks
    registered should still be practiceable by a tier-1-capped learner.
    """
    eligible_asks = [
        candidate_ask
        for candidate_ask in ask_list
        if ASK_DIFFICULTY.get((kind, candidate_ask), 2) <= max_tier
    ]
    return eligible_asks if eligible_asks else ask_list
