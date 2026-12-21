"""Held-out evaluation dataset for Model Lab benchmarking.

IMPORTANT: This test dataset is strictly for evaluation in Model Lab and is kept
separate from Phase 4's development tuning dataset (evaluation/dev_dataset.py).
"""

from evaluation.dev_dataset import EvalExample

LAB_EVAL_DATASET: list[EvalExample] = [
    # --- Billing/Payment ---
    {
        "id": "lab_bill_01",
        "text": "My credit card was billed twice for invoice #7714 this morning.",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, billing_duplicate",
    },
    {
        "id": "lab_bill_02",
        "text": "Please send an updated VAT receipt for our April subscription payment.",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, billing_invoice",
    },
    {
        "id": "lab_bill_03",
        "text": "Appreciate the prompt credit adjustment on my latest billing statement!",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, billing_praise",
    },
    # --- Delivery/Shipping ---
    {
        "id": "lab_deliv_01",
        "text": "The courier marked my parcel delivered yesterday, but nothing arrived at my address.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, delivery_missing",
    },
    {
        "id": "lab_deliv_02",
        "text": "Can you share the carrier tracking link for order #5509?",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, delivery_tracking",
    },
    {
        "id": "lab_deliv_03",
        "text": "Overnight shipping was super reliable and the box arrived undamaged.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, delivery_praise",
    },
    # --- Technical Issue ---
    {
        "id": "lab_tech_01",
        "text": "The desktop client freezes and crashes with exit code 139 when syncing files.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, technical_crash",
    },
    {
        "id": "lab_tech_02",
        "text": "Which webhook payload version does the v2 REST API currently emit?",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, technical_question",
    },
    {
        "id": "lab_tech_03",
        "text": "The new real-time sync engine is rock solid and completely fixed our lag issues.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, technical_praise",
    },
    # --- Refund/Return ---
    {
        "id": "lab_ref_01",
        "text": "The headphones arrived with a broken hinge and I want a full refund.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, refund_damaged",
    },
    {
        "id": "lab_ref_02",
        "text": "I would like to initiate a return for the extra sweater from order #8102.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, return_request",
    },
    {
        "id": "lab_ref_03",
        "text": "Got my refund back on my card in just two days, seamless experience!",
        "expected_category": "Refund/Return",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, refund_praise",
    },
    # --- Account/Login ---
    {
        "id": "lab_acct_01",
        "text": "Every password reset link expires immediately and I cannot sign into my account.",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, account_lockout",
    },
    {
        "id": "lab_acct_02",
        "text": "Where in account settings can I rotate my workspace SSO recovery codes?",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, account_settings",
    },
    {
        "id": "lab_acct_03",
        "text": "Single sign-on setup was effortless and our team logged right in.",
        "expected_category": "Account/Login",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, account_praise",
    },
    # --- General Inquiry ---
    {
        "id": "lab_gen_01",
        "text": "Could you explain your 30-day return policy before I place an order?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, policy_question",
    },
    {
        "id": "lab_gen_02",
        "text": "What volume discounts do you provide for annual nonprofit plans?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, pricing_inquiry",
    },
    {
        "id": "lab_gen_03",
        "text": "Your support team has been wonderful to work with, keep up the great work!",
        "expected_category": "General Inquiry",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, general_praise",
    },
    # --- Other/Uncertain ---
    {
        "id": "lab_oth_01",
        "text": "Hi there, just checking if anyone is online right now.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, greeting",
    },
    {
        "id": "lab_oth_02",
        "text": "Please pass along my note from Monday's meeting to whoever handles that.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, off_topic",
    },
    {
        "id": "lab_oth_03",
        "text": "Honestly I am not even sure what happened here, everything feels mixed up.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, vague_ambiguous",
    },
]

