"""Label sets, the Table 3 topic grouping, and loading of the pinned prompt files.

The labels follow Chatterji et al. (2025), "How People Use ChatGPT" (NBER w34255): work
(Appendix A.1), intent (A.2) and topic (A.3), whose 24 categories Table 3 groups into 7.
"""

import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Keys are the labeller's answers to the work prompt.
WORK_CODES = {"1": "work", "0": "non_work"}

INTENTS = ("asking", "doing", "expressing")

# Appendix A.3's order, which taxonomy/label-batch-prompt.txt keeps.
TOPIC_CATEGORIES = (
    "edit_or_critique_provided_text",
    "argument_or_summary_generation",
    "personal_writing_or_communication",
    "write_fiction",
    "how_to_advice",
    "creative_ideation",
    "tutoring_or_teaching",
    "translation",
    "mathematical_calculation",
    "computer_programming",
    "purchasable_products",
    "cooking_and_recipes",
    "health_fitness_beauty_or_self_care",
    "specific_info",
    "greetings_and_chitchat",
    "relationships_and_personal_reflection",
    "games_and_role_play",
    "asking_about_the_model",
    "create_an_image",
    "analyze_an_image",
    "generate_or_retrieve_other_media",
    "data_analysis",
    "unclear",
    "other",
)

TOPIC_GROUPS = ("writing", "practical_guidance", "technical_help", "multimedia",
                "seeking_information", "self_expression", "other_unknown")

# Table 3, each group's categories in the paper's order.
_TABLE_3 = {
    "writing": ("edit_or_critique_provided_text", "personal_writing_or_communication", "translation",
                "argument_or_summary_generation", "write_fiction"),
    "practical_guidance": ("how_to_advice", "tutoring_or_teaching", "creative_ideation",
                           "health_fitness_beauty_or_self_care"),
    "technical_help": ("mathematical_calculation", "data_analysis", "computer_programming"),
    "multimedia": ("create_an_image", "analyze_an_image", "generate_or_retrieve_other_media"),
    "seeking_information": ("specific_info", "purchasable_products", "cooking_and_recipes"),
    "self_expression": ("greetings_and_chitchat", "relationships_and_personal_reflection",
                        "games_and_role_play"),
    "other_unknown": ("asking_about_the_model", "other", "unclear"),
}

GROUP_OF = {category: group for group, categories in _TABLE_3.items() for category in categories}

PLATFORMS = ("chatgpt", "gemini", "claude", "ai_mode")

# How the prompt templates begin, so a paste of a prompt can be told from a reply.
PROMPT_OPENINGS = ("I need you to label", "I need realistic example conversations")

# sha256 of each file in taxonomy/ that load_prompt may return. Editing a prompt means a new pin
# here and a line in the design doc (the v3 design's for v3- prompts).
PINNED = {
    "label-batch-prompt.txt": "5798d8d91e88ae090986d80aad3a73f287ac5b5f89dbd417080612a3fb5cd3c3",
    "generate-batch-prompt.txt": "339078a5f9ec269379485b572d7c63d34a93a0cc31fc65f4ccc1e206e6ae5984",
    "generate-batch-prompt.test.txt": "4eb332a4e549f671c031b7f76f2f413bc7b05a6eac02170d05ddf91b41b1ae4b",
    "v3-label-prompt.txt": "601810e9fe69ec247e6f51c9771143981eee43684a09a1c3781e6ebd03d65f03",
    "v3-generate-prompt.txt": "9e1ed772246ed71bf7dd8ec5363ff82f5fc54aa0b177f18e25c2f200d9059616",
    "v3-generate-prompt.test.txt": "da32dea72f95bbcd1acaab9915ee9606d1f87b69e1f345114d8fc6ef22d68392",
}


class PromptChanged(Exception):
    """A prompt file does not match its pin, or has none."""


def load_prompt(name: str, root: Path = REPO_ROOT) -> str:
    """Return the text of root/taxonomy/<name>, refusing it unless its sha256 is PINNED[name]."""
    if name not in PINNED:
        raise PromptChanged(f"taxonomy/{name} has no pin in chatcls.taxonomy.PINNED")
    data = (Path(root) / "taxonomy" / name).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != PINNED[name]:
        raise PromptChanged(f"taxonomy/{name} has sha256 {digest}, but its pin is {PINNED[name]}. "
                            "If the edit is deliberate, update PINNED and add a line to the design doc.")
    # Decode the bytes that were hashed instead of reading the file again, so the text returned is
    # exactly the pinned text.
    return data.decode("utf-8")
