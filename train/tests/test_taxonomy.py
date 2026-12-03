import hashlib, re, shutil
import pytest
from chatcls import taxonomy as t

def test_every_category_maps_to_one_group():
    assert len(t.TOPIC_CATEGORIES) == 24 and sorted(t.GROUP_OF) == sorted(t.TOPIC_CATEGORIES)
    assert set(t.GROUP_OF.values()) == set(t.TOPIC_GROUPS)

def test_group_sizes_match_table_3():
    sizes = {g: list(t.GROUP_OF.values()).count(g) for g in t.TOPIC_GROUPS}
    assert sizes == {"writing": 5, "practical_guidance": 4, "technical_help": 3, "multimedia": 3,
                     "seeking_information": 3, "self_expression": 3, "other_unknown": 3}

def test_table_3_spot_checks():
    g = t.GROUP_OF
    assert g["translation"] == "writing" and g["creative_ideation"] == "practical_guidance"
    assert g["data_analysis"] == "technical_help" and g["cooking_and_recipes"] == "seeking_information"
    assert g["games_and_role_play"] == "self_expression" and g["asking_about_the_model"] == "other_unknown"
    assert g["generate_or_retrieve_other_media"] == "multimedia"

def test_categories_match_the_label_prompt():
    names = re.findall(r"^- \*\*([a-z_]+)\*\*:", t.load_prompt("label-batch-prompt.txt"), re.M)
    assert tuple(names) == t.TOPIC_CATEGORIES

def test_prompt_pins():
    for name, digest in [("label-batch-prompt.txt", "5798d8d91e88ae090986d80aad3a73f287ac5b5f89dbd417080612a3fb5cd3c3"),
                         ("generate-batch-prompt.txt", "339078a5f9ec269379485b572d7c63d34a93a0cc31fc65f4ccc1e206e6ae5984"),
                         ("generate-batch-prompt.test.txt", "4eb332a4e549f671c031b7f76f2f413bc7b05a6eac02170d05ddf91b41b1ae4b"),
                         ("v3-label-prompt.txt", "601810e9fe69ec247e6f51c9771143981eee43684a09a1c3781e6ebd03d65f03"),
                         ("v3-generate-prompt.txt", "7788bc2ab000ef9e2ea0f89f69bd40ed555628cf95804647acdcefe66be1a12f"),
                         ("v3-generate-prompt.test.txt", "a18d48570b03587f75ba13bfc57020ac04323d99b71fb188d62cc885f8866303")]:
        assert hashlib.sha256((t.REPO_ROOT / "taxonomy" / name).read_bytes()).hexdigest() == digest

def test_changed_prompt_is_refused(tmp_path):
    shutil.copytree(t.REPO_ROOT / "taxonomy", tmp_path / "taxonomy")
    with open(tmp_path / "taxonomy" / "label-batch-prompt.txt", "a") as f:
        f.write(" ")
    with pytest.raises(t.PromptChanged):
        t.load_prompt("label-batch-prompt.txt", root=tmp_path)

def test_unpinned_prompt_is_refused():
    # The smoke test exists in taxonomy/ but has no pin, so the refusal cannot come from a missing file.
    with pytest.raises(t.PromptChanged):
        t.load_prompt("label-batch-smoke-test.txt")

def test_pinned_prompts_are_the_templates():
    # A pin dropped from PINNED would otherwise surface only when something loads that prompt.
    assert set(t.PINNED) == {"label-batch-prompt.txt", "generate-batch-prompt.txt", "generate-batch-prompt.test.txt",
                             "v3-label-prompt.txt", "v3-generate-prompt.txt", "v3-generate-prompt.test.txt"}

def test_every_pinned_prompt_loads():
    # test_prompt_pins checks the files, not PINNED, so a wrong digest in PINNED would otherwise
    # surface only when a later task loads that file. Each template must also start with one of
    # PROMPT_OPENINGS, or a pasted prompt could pass for a reply.
    for name in t.PINNED:
        assert t.load_prompt(name).startswith(t.PROMPT_OPENINGS)
