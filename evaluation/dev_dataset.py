"""Development evaluation dataset for Swapdel model benchmarking.

IMPORTANT: This is a curated DEVELOPMENT EVALUATION DATASET for iterative engineering
and model comparison — NOT a statistically representative production benchmark.
"""

from typing import TypedDict


class EvalExample(TypedDict):
    """Single labeled evaluation sample."""

    id: str
    text: str
    expected_category: str
    expected_sentiment: str
    traits: str


DEV_EVAL_DATASET: list[EvalExample] = [
    # --- Billing/Payment (problems vs pricing inquiries) ---
    {
        "id": "bill_01",
        "text": "My payment was deducted twice for the same order.",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, short, billing_error",
    },
    {
        "id": "bill_02",
        "text": "I see an unauthorized $49.99 charge on my credit card statement from yesterday and my invoice shows I already paid last week.",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, long, billing_error",
    },
    {
        "id": "bill_03",
        "text": "Could you resend the PDF invoice for order #4821 so I can file my expense report?",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, billing_request",
    },
    {
        "id": "bill_04",
        "text": "Thanks for quickly fixing the duplicate invoice charge on my account, everything looks accurate now!",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, billing_resolved",
    },
    # --- Delivery/Shipping (complaints vs general delivery inquiries) ---
    {
        "id": "deliv_01",
        "text": "My package has not arrived even though the estimated delivery date has passed.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, delivery_complaint",
    },
    {
        "id": "deliv_02",
        "text": "Tracking shows my shipment has been stuck in the Memphis facility for six straight days without moving.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, delivery_complaint",
    },
    {
        "id": "deliv_03",
        "text": "Where can I check the live tracking status for shipment #99201?",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, short, shipment_tracking",
    },
    {
        "id": "deliv_04",
        "text": "My parcel arrived two days early in perfect condition, really appreciate the fast courier service.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, delivery_praise",
    },
    # --- Technical Issue (bugs/crashes vs account access) ---
    {
        "id": "tech_01",
        "text": "The mobile app crashes with a fatal error whenever I try to upload a PDF attachment.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, technical_crash",
    },
    {
        "id": "tech_02",
        "text": "After the latest update, the analytics dashboard throws HTTP 500 timeouts when exporting CSV reports over 500 rows.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, long, technical_bug",
    },
    {
        "id": "tech_03",
        "text": "The application crashes whenever I try to log into my account.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, multi_issue_tech_vs_account",
    },
    {
        "id": "tech_04",
        "text": "Everything on the web app has been super fast and bug-free since your patch yesterday, great job!",
        "expected_category": "Technical Issue",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, technical_praise",
    },
    # --- Refund/Return (actual requests vs return policy questions) ---
    {
        "id": "ref_01",
        "text": "I received a damaged product and want a refund.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, refund_request",
    },
    {
        "id": "ref_02",
        "text": "I opened the box and the ceramic mug was shattered inside, so please send me a prepaid return label for a full refund.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, long, return_request",
        },
    {
        "id": "ref_03",
        "text": "I'd like to return the unopened keyboard I bought yesterday and get it refunded to my original card.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, return_request",
    },
    {
        "id": "ref_04",
        "text": "Thank you for processing my return so smoothly, the refund already appeared in my bank account!",
        "expected_category": "Refund/Return",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, refund_praise",
    },
    # --- Account/Login (credentials, lockout, 2FA) ---
    {
        "id": "acct_01",
        "text": "I forgot my password and cannot access my account.",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, short, account_access",
    },
    {
        "id": "acct_02",
        "text": "My account is locked after changing my phone number because two-factor authentication codes go to my old SIM.",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, long, account_2fa",
    },
    {
        "id": "acct_03",
        "text": "How do I update my account email address and enable two-factor authentication in settings?",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, account_settings",
    },
    {
        "id": "acct_04",
        "text": "Account recovery worked right away and I'm back in—thanks for the clear instructions!",
        "expected_category": "Account/Login",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, account_resolved",
    },
    # --- General Inquiry (policy, pricing, general shipping info, greetings) ---
    {
        "id": "gen_01",
        "text": "Can you tell me about your return policy?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, short, return_policy_question",
    },
    {
        "id": "gen_02",
        "text": "What are your pricing tiers for a team of 15 users, and do you offer annual discounts?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, pricing_inquiry",
    },
    {
        "id": "gen_03",
        "text": "Do you offer international shipping to Canada and what are your standard shipping timeframes?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, general_delivery_inquiry",
    },
    {
        "id": "gen_04",
        "text": "Love your products and customer service—just wanted to ask if you plan to launch a dark mode soon!",
        "expected_category": "General Inquiry",
        "expected_sentiment": "POSITIVE",
        "traits": "positive, general_question",
    },
    # --- Other/Uncertain (ambiguous, off-topic, multi-issue confusion) ---
    {
        "id": "oth_01",
        "text": "Hello, testing if someone is available right now.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, short, ambiguous_greeting",
    },
    {
        "id": "oth_02",
        "text": "The color looks slightly different in person and I am not sure whether to keep it or ask a question about warranty.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, ambiguous_intent",
    },
    {
        "id": "oth_03",
        "text": "Something went wrong earlier with everything I tried and nothing makes sense anymore, please help.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEGATIVE",
        "traits": "negative, vague_ambiguous",
    },
    {
        "id": "oth_04",
        "text": "Quick note: my teammate mentioned something yesterday about Tuesday's call and asked me to forward this.",
        "expected_category": "Other/Uncertain",
        "expected_sentiment": "NEUTRAL",
        "traits": "neutral, off_topic",
    },
]
