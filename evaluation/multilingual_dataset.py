"""Labeled multilingual evaluation dataset in English (en), Hindi (hi), and Marathi (mr).

NOTE: Curated development/evaluation set for comparing multilingual model performance
across English, Hindi, and Marathi support tickets — not a production benchmark.
"""

from typing import TypedDict


class MultilingualEvalExample(TypedDict):
    id: str
    language: str
    text: str
    expected_category: str
    expected_sentiment: str


MULTILINGUAL_EVAL_DATASET: list[MultilingualEvalExample] = [
    # --- English (6 samples) ---
    {
        "id": "en_01",
        "language": "en",
        "text": "My payment was deducted twice for the same order.",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "en_02",
        "language": "en",
        "text": "My package has not arrived even though the delivery date passed.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "en_03",
        "language": "en",
        "text": "The mobile app crashes with error 500 whenever I open reports.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "en_04",
        "language": "en",
        "text": "I received a damaged item and want a full refund.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "en_05",
        "language": "en",
        "text": "I forgot my password and cannot log into my account.",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "en_06",
        "language": "en",
        "text": "Could you tell me about your 30-day return policy?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
    },
    {
        "id": "en_07",
        "language": "en",
        "text": "Thank you for the super fast delivery and great customer service!",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "POSITIVE",
    },
    # --- Hindi (7 samples) ---
    {
        "id": "hi_01",
        "language": "hi",
        "text": "मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं, कृपया जांच करें।",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "hi_02",
        "language": "hi",
        "text": "मेरा पार्सल अभी तक नहीं पहुंचा है जबकि डिलीवरी की तारीख निकल चुकी है।",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "hi_03",
        "language": "hi",
        "text": "जब भी मैं रिपोर्ट खोलता हूँ, मोबाइल ऐप बार-बार क्रैश हो जाता है।",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "hi_04",
        "language": "hi",
        "text": "मुझे टूटा हुआ सामान मिला है, मुझे पूरा रिफंड चाहिए।",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "hi_05",
        "language": "hi",
        "text": "मैं अपना पासवर्ड भूल गया हूँ और अपने खाते में लॉगिन नहीं कर पा रहा हूँ।",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "hi_06",
        "language": "hi",
        "text": "कृपया बताएं कि आपकी रिटर्न पॉलिसी कितने दिनों की है?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
    },
    {
        "id": "hi_07",
        "language": "hi",
        "text": "आपकी तेज़ डिलीवरी और बेहतरीन ग्राहक सेवा के लिए बहुत-बहुत धन्यवाद!",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "POSITIVE",
    },
    # --- Marathi (7 samples) ---
    {
        "id": "mr_01",
        "language": "mr",
        "text": "माझ्या ऑर्डरचे पैसे दोनदा कापले गेले आहेत, कृपया तपासा.",
        "expected_category": "Billing/Payment",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "mr_02",
        "language": "mr",
        "text": "डिलिव्हरीची तारीख निघून गेली तरी माझे पार्सल अजून आलेले नाही.",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "mr_03",
        "language": "mr",
        "text": "रिपोर्ट उघडताना तुमचे अ‍ॅप वारंवार क्रॅश होत आहे आणि एरर येतो.",
        "expected_category": "Technical Issue",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "mr_04",
        "language": "mr",
        "text": "मला खराब झालेले उत्पादन मिळाले आहे आणि मला पूर्ण परतावा हवा आहे.",
        "expected_category": "Refund/Return",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "mr_05",
        "language": "mr",
        "text": "मी माझा पासवर्ड विसरलो आहे आणि खात्यात लॉगिन करू शकत नाही.",
        "expected_category": "Account/Login",
        "expected_sentiment": "NEGATIVE",
    },
    {
        "id": "mr_06",
        "language": "mr",
        "text": "कृपया तुमच्या ३० दिवसांच्या रिटर्न पॉलिसीबद्दल माहिती द्याल का?",
        "expected_category": "General Inquiry",
        "expected_sentiment": "NEUTRAL",
    },
    {
        "id": "mr_07",
        "language": "mr",
        "text": "खूप जलद डिलिव्हरी आणि उत्तम मदतीबद्दल मनापासून धन्यवाद!",
        "expected_category": "Delivery/Shipping",
        "expected_sentiment": "POSITIVE",
    },
]
