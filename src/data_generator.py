"""Deterministic synthetic data generator for B2B SaaS support tickets.

Generates ~12,000 support tickets strictly using features available at ticket
creation time (zero target leakage), with a realistic ~14% SLA breach /
engineering escalation rate driven by non-linear operational interactions.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "tickets.csv"

CUSTOMER_TIERS = ["Enterprise", "Growth", "Starter"]
TICKET_CHANNELS = ["API_Alert", "Email", "Chat", "Portal"]
ISSUE_CATEGORIES = ["Auth", "Billing", "API", "DataSync", "UI"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_tickets(n_tickets: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic synthetic SaaS support ticket dataset.

    Args:
        n_tickets: Number of tickets to generate.
        seed: Random seed for full reproducibility.

    Returns:
        DataFrame with intake-time features and binary target ``escalated``.
    """
    rng = np.random.default_rng(seed)

    # 1. Account & customer context available at ticket creation
    customer_tier = rng.choice(
        CUSTOMER_TIERS, size=n_tickets, p=[0.22, 0.43, 0.35]
    )

    account_arr_k = np.empty(n_tickets, dtype=float)
    ent_mask = customer_tier == "Enterprise"
    gro_mask = customer_tier == "Growth"
    sta_mask = customer_tier == "Starter"

    account_arr_k[ent_mask] = rng.lognormal(mean=np.log(120.0), sigma=0.45, size=ent_mask.sum())
    account_arr_k[gro_mask] = rng.lognormal(mean=np.log(28.0), sigma=0.42, size=gro_mask.sum())
    account_arr_k[sta_mask] = rng.lognormal(mean=np.log(5.5), sigma=0.48, size=sta_mask.sum())
    account_arr_k = np.round(np.clip(account_arr_k, 1.2, 450.0), 1)

    # Larger orgs naturally have more concurrent open tickets and prior breaches
    lam_open = np.where(ent_mask, 4.2, np.where(gro_mask, 2.0, 0.9))
    open_tickets_in_org = np.clip(rng.poisson(lam=lam_open), 0, 20)

    lam_breaches = np.where(ent_mask, 1.15, np.where(gro_mask, 0.55, 0.25))
    past_30d_breaches = np.clip(rng.poisson(lam=lam_breaches), 0, 8)

    # 2. Ticket metadata & channel / category
    issue_category = rng.choice(
        ISSUE_CATEGORIES, size=n_tickets, p=[0.18, 0.16, 0.25, 0.21, 0.20]
    )

    # API & DataSync issues more likely to arrive via API_Alert or Portal
    ticket_channel = np.empty(n_tickets, dtype=object)
    tech_mask = np.isin(issue_category, ["API", "DataSync", "Auth"])
    ticket_channel[tech_mask] = rng.choice(
        TICKET_CHANNELS, size=tech_mask.sum(), p=[0.24, 0.28, 0.23, 0.25]
    )
    ticket_channel[~tech_mask] = rng.choice(
        TICKET_CHANNELS, size=(~tech_mask).sum(), p=[0.04, 0.44, 0.34, 0.18]
    )

    # 3. Timing & support operations load at creation time
    is_weekend = rng.binomial(1, p=0.22, size=n_tickets)
    hour_probs = np.array([
        0.015, 0.012, 0.010, 0.010, 0.012, 0.018,
        0.030, 0.048, 0.068, 0.082, 0.085, 0.078,
        0.068, 0.074, 0.078, 0.072, 0.060, 0.048,
        0.036, 0.026, 0.022, 0.020, 0.019, 0.019,
    ])
    hour_probs /= hour_probs.sum()
    created_hour = rng.choice(np.arange(24), size=n_tickets, p=hour_probs)

    off_hours = ((created_hour < 7) | (created_hour >= 19)).astype(float)
    base_queue = np.where(is_weekend == 1, 17.5, 13.5) + 4.5 * ((created_hour >= 9) & (created_hour <= 15))
    agent_queue_load = np.clip(
        np.round(rng.normal(loc=base_queue, scale=5.5)).astype(int), 2, 42
    )

    # 4. Text / payload signals available at intake
    has_error_code_prob = np.where(
        np.isin(issue_category, ["API", "DataSync"]),
        0.58,
        np.where(issue_category == "Auth", 0.40, 0.14),
    )
    has_error_code_prob = np.where(ticket_channel == "API_Alert", np.minimum(0.85, has_error_code_prob + 0.22), has_error_code_prob)
    has_error_code = rng.binomial(1, p=has_error_code_prob)

    sentiment_base = (
        -0.08
        - 0.18 * (has_error_code == 1)
        - 0.12 * (past_30d_breaches >= 2)
        - 0.10 * (issue_category == "Billing")
        + 0.08 * (ticket_channel == "Portal")
    )
    sentiment_score = np.round(
        np.clip(rng.normal(loc=sentiment_base, scale=0.38), -1.0, 1.0), 3
    )

    desc_base = np.where(
        ticket_channel == "API_Alert",
        420.0,
        np.where(has_error_code == 1, 560.0, 310.0),
    )
    description_length = np.clip(
        np.round(rng.lognormal(mean=np.log(desc_base), sigma=0.52)).astype(int),
        35,
        2400,
    )

    # 5. Non-linear latent escalation / SLA breach risk
    is_tech_cat = np.isin(issue_category, ["API", "DataSync"]).astype(float)
    is_auth = (issue_category == "Auth").astype(float)
    is_api_alert = (ticket_channel == "API_Alert").astype(float)
    is_chat = (ticket_channel == "Chat").astype(float)

    # Non-linear operational thresholds & interactions
    queue_overload = (agent_queue_load >= 21).astype(float)
    severe_queue = (agent_queue_load >= 26).astype(float)
    neg_sentiment = np.maximum(0.0, -sentiment_score)
    very_neg_sentiment = (sentiment_score < -0.30).astype(float)
    high_arr = (account_arr_k >= 60.0).astype(float)

    base_risk = (
        -3.75
        + 0.30 * ent_mask.astype(float)
        + 0.12 * gro_mask.astype(float)
        + 0.18 * np.log1p(account_arr_k / 50.0)
        + 0.10 * np.minimum(open_tickets_in_org, 8)
        + 0.28 * past_30d_breaches
        + 0.35 * has_error_code
        + 0.30 * is_tech_cat
        + 0.18 * is_auth
        + 0.22 * is_api_alert
        - 0.15 * is_chat
        + 0.55 * neg_sentiment
        + 0.45 * queue_overload
        + 0.25 * is_weekend
        + 0.22 * off_hours
    )

    # Strong non-linear & interaction effects captured by gradient-boosted trees
    interaction_risk = (
        1.85 * (is_tech_cat * has_error_code * queue_overload)
        + 1.55 * (ent_mask.astype(float) * (past_30d_breaches >= 2).astype(float) * very_neg_sentiment)
        + 1.45 * ((is_weekend == 1).astype(float) * off_hours * severe_queue)
        + 1.35 * ((open_tickets_in_org >= 4).astype(float) * (issue_category == "DataSync").astype(float) * has_error_code)
        + 1.30 * (high_arr * is_api_alert * (agent_queue_load >= 18).astype(float))
        + 1.05 * ((description_length > 750).astype(float) * very_neg_sentiment * is_auth)
        - 0.95 * ((customer_tier == "Starter").astype(float) * (issue_category == "Billing").astype(float) * (has_error_code == 0).astype(float))
    )

    noise = rng.normal(0.0, 0.22, size=n_tickets)
    prob = _sigmoid(base_risk + interaction_risk + noise)
    escalated = rng.binomial(1, p=prob)

    df = pd.DataFrame({
        "ticket_id": [f"TKT-{100001 + i}" for i in range(n_tickets)],
        "customer_tier": customer_tier,
        "account_arr_k": account_arr_k,
        "open_tickets_in_org": open_tickets_in_org,
        "ticket_channel": ticket_channel,
        "issue_category": issue_category,
        "sentiment_score": sentiment_score,
        "description_length": description_length,
        "has_error_code": has_error_code,
        "created_hour": created_hour,
        "is_weekend": is_weekend,
        "agent_queue_load": agent_queue_load,
        "past_30d_breaches": past_30d_breaches,
        "escalated": escalated,
    })

    return df


def main(output_path: Path = DEFAULT_OUTPUT_PATH, n_tickets: int = 12000, seed: int = 42) -> Path:
    """Generate and persist the SaaS support ticket dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_tickets(n_tickets=n_tickets, seed=seed)
    df.to_csv(output_path, index=False)
    pos_rate = df["escalated"].mean() * 100.0
    print(f"Saved {len(df):,} tickets to {output_path} (escalation rate: {pos_rate:.2f}%)")
    return output_path


if __name__ == "__main__":
    main()
