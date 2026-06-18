"""Relevance validation: checks if user input relates to The Geek Cat brand."""

import re

GEEKCAT_DOMAINS = {"thegeekcat.de", "thegeekcat.com", "geekcat.de"}

GEEKCAT_KEYWORDS = {
    "geek", "katze", "katzen", "it", "programmierer", "entwickler", "admin", "server",
    "t-shirt", "tasse", "sticker", "hoodie", "merch", "print-on-demand", "bedrucken",
    "shop", "produkt", "design", "logo", "marketing", "social media", "kopie", "copy",
    "werbung", "post", "artikel", "mode", "bekleidung", "geschenk", "geschenkidee",
    "nerd", "nerdig", "sarkasmus", "humor", "witz", "lustig", "katzenliebhaber",
    "pixel", "code", "coding", "bug", "debug", "linux", "terminal", "shell",
    "entwicklerhumor", "it-humor", "cat", "cats", "geekcat",
    "research", "trends", "trending", "markt", "marktanalyse", "analyse",
    "merchandise", "apparel", "clothing", "gift", "present", "print on demand",
    "programmer", "developer", "sysadmin", "coding", "debugging", "sarcastic",
    "feline", "kitten", "pet", "animal", "humor", "funny",
    "camiseta", "taza", "pegatina", "sudorera", "regalo", "mercadotecnia",
    "programador", "desarrollador", "gato", "gatos", "humor", "geek",
}

GEEKCAT_IRRELEVANT_PATTERNS = [
    r"\b(recipe|cooking|baking|kitchen|dinner|lunch|breakfast|kochen|backen|rezept|koch|back|küche|ingredient)\b",
    r"\b(sports|football|soccer|basketball|tennis|fussball|fußball|sport|team|player|trainer|stadium|match|game|league|championship)\b",
    r"\b(stock|stock market|investing|invest|trading|trade|aktien|investieren|finanz|bank|konto|finance|financial|portfolio)\b",
    r"\b(politics|political|election|voting|vote|parliament|politik|wahl|regierung|präsident|president|minister|senator|congress|government)\b",
    r"\b(health|medical|hospital|doctor|symptom|treatment|gesundheit|krankenhaus|arzt|krankheit|medizin|headache|pain|surgery|diagnosis|disease|patient|clinic)\b",
    r"\b(hotel|flight|airline|travel agency|reise|urlaub|hotel|flug|tourist|tourism|vacation|destination|booking)\b",
    r"\b(weather|forecast|rain|temperature|wetter|vorhersage|climate|sunny|cloudy)\b",
    r"\b(math|homework|exam|test|lesson|classroom|unterricht|hausaufgabe|prüfung|assignment|grade|school|university|college)\b",
    r"\b(movie|film|actor|actress|singer|album|concert|tv show|television|netflix)\b",
]

IRRELEVANT_RESPONSES: dict[str, str] = {
    "de": (
        "Es tut mir leid, aber das liegt außerhalb meines Fachbereichs. "
        "Ich bin der Marketing-Assistent von **The Geek Cat** \u2013 "
        "einem deutschen Print-on-Demand-Store für sarkastische IT- und Katzen-Merchandise. "
        "Ich kann dir bei der Erstellung von Marketingtexten, Bildprompts, "
        "SEO-Metadaten und Social-Media-Beiträgen für The Geek Cat Produkte helfen. "
        "Bitte versuche es mit einer Anfrage zu diesem Thema."
    ),
    "en": (
        "Sorry, that\u2019s outside my area of expertise. "
        "I\u2019m the marketing assistant for **The Geek Cat** \u2013 "
        "a German print-on-demand store selling sarcastic IT/cat-themed merchandise. "
        "I can help you create marketing copy, image prompts, SEO metadata, "
        "and social media posts for The Geek Cat products. "
        "Please try a request related to this topic."
    ),
    "es": (
        "Lo siento, eso está fuera de mi área de especialización. "
        "Soy el asistente de marketing de **The Geek Cat** \u2013 "
        "una tienda alemana de print-on-demand que vende merchandising sarcástico de TI y gatos. "
        "Puedo ayudarte a crear textos de marketing, prompts de imágenes, "
        "metadatos SEO y publicaciones para redes sociales de productos The Geek Cat. "
        "Por favor, intenta con una solicitud relacionada con este tema."
    ),
}

NO_PRODUCT_CONTEXT_RESPONSE: dict[str, str] = {
    "de": (
        "Bevor ich einen Social-Media-Beitrag oder SEO-Metadaten erstellen kann, "
        "ben\u00f6tige ich zun\u00e4chst ein Produktdesign oder einen Bild-Prompt. "
        "Bitte erstelle zuerst einen Bild-Prompt oder lade ein Produktbild / Logo hoch. "
        "Du kannst auch einen Link zu einem Produkt angeben, damit ich die Informationen daraus verwenden kann."
    ),
    "en": (
        "Before I can create a social media post or SEO metadata, "
        "I need a product design or image prompt first. "
        "Please create an image prompt or upload a product image / logo. "
        "You can also provide a link to a product so I can use the information from it."
    ),
    "es": (
        "Antes de poder crear una publicaci\u00f3n o metadatos SEO, "
        "necesito primero un dise\u00f1o de producto o un prompt de imagen. "
        "Por favor, crea un prompt de imagen o sube una imagen del producto / logo. "
        "Tambi\u00e9n puedes proporcionar un enlace a un producto para usar la informaci\u00f3n del mismo."
    ),
}

CREATION_KEYWORDS = re.compile(
    r"(create|erstelle|crea|generate|genera|generar|write|schreib|escribe|make|mach|haz)"
    r"(\s+\w+){0,4}\s*(post|beitrag|publicación|entry|eintrag)"
    r"|(create|generate|genera|write|make|erstelle|crea)"
    r"(\s+\w+){0,4}\s*(seo|social media|instagram|facebook|linkedin|tweet|thread|image|bild|imagen|logo|design|diseño|caption|text|copy)"
    r"|(instagram|social media|post|seo)\s+(post|beitrag|metadaten|metadata|meta)"
    r"|prompt\s*(für|for|para|de)\s*(ein|a|un)?\s*(bild|image|imagen|logo)"
    r"|(crear|generar|escribir|hacer)\s+(una\s+)?(publicación|imagen|logo)"
    r"|(einen|ein)\s+(beitrag|post|social.media|bild|logo)\s+(erstellen|generieren|schreiben|machen)",
    re.IGNORECASE,
)


MOCKUP_REGEX = re.compile(
    r"(create|generate|make|erstelle|generiere|mach|crea|genera|haz)"
    r"(\s+\w+){0,4}\s*(mockup|muckup|mocup|product.?visual|produkt.?visualisierung)"
    r"|mockup|muckup",
    re.IGNORECASE,
)

PRODUCT_TYPE_REGEX = re.compile(
    r"(t.?shirt|shirt|camiseta|playera|remera|hoodie|kapuzenpullover|sudorera"
    r"|mug|tasse|cup|taza"
    r"|sticker|aufkleber|pegatina|calcomanía"
    r"|sweatshirt|pullover|beanie|mütze|hat|cap"
    r"|phone.?case|hülle|funda"
    r"|poster|plakat|póster"
    r"|canvas|leinwand|lienzo"
    r"|tote.?bag|tasche|bolsa)",
    re.IGNORECASE,
)


def _product_type_from_messages(messages: list[dict]) -> str:
    """Scan messages for product type mentions when none found in user text."""
    if not messages:
        return "sticker"
    for msg in reversed(messages):
        content = str(msg.get("content") or "")
        if content:
            match = PRODUCT_TYPE_REGEX.search(content)
            if match:
                raw = match.group(1).lower()
                mapping = {
                    "t-shirt": "tshirt", "t_shirt": "tshirt", "t shirt": "tshirt", "shirt": "tshirt",
                    "camiseta": "tshirt", "playera": "tshirt", "remera": "tshirt",
                    "hoodie": "hoodie", "kapuzenpullover": "hoodie", "sudorera": "hoodie",
                    "mug": "mug", "tasse": "mug", "cup": "mug", "taza": "mug",
                    "sticker": "sticker", "aufkleber": "sticker", "pegatina": "sticker", "calcomanía": "sticker",
                }
                return mapping.get(raw, "sticker")
        suggestions = msg.get("suggestions") or []
        for s in suggestions:
            action = str(s.get("action", "") or "")
            if action.startswith("create_mockup_"):
                return action.replace("create_mockup_", "")
    return "sticker"


def extract_product_type(text: str, thread: dict | None = None) -> str:
    match = PRODUCT_TYPE_REGEX.search(text or "")
    if match:
        raw = match.group(1).lower()
        mapping = {
            "t-shirt": "tshirt", "t_shirt": "tshirt", "t shirt": "tshirt", "shirt": "tshirt",
            "camiseta": "tshirt", "playera": "tshirt", "remera": "tshirt",
            "hoodie": "hoodie", "kapuzenpullover": "hoodie", "sudorera": "hoodie",
            "mug": "mug", "tasse": "mug", "cup": "mug", "taza": "mug",
            "sticker": "sticker", "aufkleber": "sticker", "pegatina": "sticker", "calcomanía": "sticker",
        }
        return mapping.get(raw, "sticker")
    if thread:
        return _product_type_from_messages(thread.get("messages", []) or [])
    return "sticker"


def has_explicit_product_type(text: str, thread: dict | None = None) -> bool:
    """Check if a product type is explicitly mentioned in the text or thread messages."""
    if PRODUCT_TYPE_REGEX.search(text or ""):
        return True
    if thread:
        for msg in thread.get("messages", []):
            if PRODUCT_TYPE_REGEX.search(str(msg.get("content") or "")):
                return True
    return False


def is_mockup_request(text: str) -> bool:
    return bool(MOCKUP_REGEX.search(text or ""))


def extract_mockup_instruction(text: str) -> str:
    """Extract the custom instruction (e.g. 'in pink') from a mockup request."""
    text = MOCKUP_REGEX.sub("", text or "").strip()
    text = PRODUCT_TYPE_REGEX.sub("", text).strip()
    text = re.sub(r"\b(for|this|product|the|a|an|my|our|your)\b", "", text, flags=re.IGNORECASE).strip()
    return text[:200]


def is_creation_request(text: str) -> bool:
    return bool(CREATION_KEYWORDS.search(text))


EVALUATION_TARGET_PREFIXES: dict[str, str] = {
    "\U0001f3a8": "image_prompt_generator",
    "\U0001f50e": "seo_generator",
    "**Image Prompt**": "image_prompt_generator",
    "\U0001f5bc": "image_generator",
}


def determine_evaluation_target_node(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        if msg.get("is_image_prompt"):
            return "image_prompt_generator"
        if msg.get("image_url"):
            return "image_generator"
        content = str(msg.get("content") or "").strip()
        for prefix, node in EVALUATION_TARGET_PREFIXES.items():
            if content.startswith(prefix):
                return node
        return "copywriter"
    return "copywriter"


def is_geekcat_related(text: str) -> bool:
    lower = (text or "").strip().lower()
    if not lower or len(lower) < 5:
        return True

    def _has_keyword(text: str, kw: str) -> bool:
        if len(kw) <= 2:
            return bool(re.search(rf"\b{re.escape(kw)}\b", text))
        return kw in text

    for pattern in GEEKCAT_IRRELEVANT_PATTERNS:
        if re.search(pattern, lower):
            for keyword in GEEKCAT_KEYWORDS:
                if _has_keyword(lower, keyword):
                    return True
            return False

    for keyword in GEEKCAT_KEYWORDS:
        if _has_keyword(lower, keyword):
            return True

    for domain in GEEKCAT_DOMAINS:
        if domain in lower:
            return True

    return True


def has_product_context(thread_dict: dict | None, instruction: str = "") -> bool:
    from backend.api.content_utils import extract_urls

    if not thread_dict:
        return bool(instruction.strip())
    messages = thread_dict.get("messages", [])
    for msg in messages:
        if msg.get("is_image_prompt"):
            return True
    for msg in messages:
        if msg.get("image_url"):
            return True
    if thread_dict.get("uploaded_image_url"):
        return True
    if thread_dict.get("product_context") or thread_dict.get("product_skus"):
        return True
    if instruction.strip() and extract_urls(instruction):
        return True
    if instruction.strip() and PRODUCT_TYPE_REGEX.search(instruction):
        return True
    for msg in messages:
        if msg.get("role") == "assistant" and str(msg.get("content") or "").startswith("\U0001f3a8"):
            return True
    return False
