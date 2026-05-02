from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FamilyBEvalCase:
    task_id: str
    template_id: str
    case_id: str
    clue_a_token: str
    clue_b_token: str
    target_token: str
    candidate_tokens: list[str]
    prompt_tokens: list[str]


@dataclass(frozen=True)
class FamilyBTemplate:
    template_id: str
    verb_token: str
    prep_token: str
    article_token: str


@dataclass(frozen=True)
class FamilyBSuite:
    name: str
    description: str
    vocab_tokens: list[str]
    train_corpus_tokens: list[str]
    val_corpus_tokens: list[str]
    test_corpus_tokens: list[str]
    eval_cases: list[FamilyBEvalCase]
    task_ids: list[str]
    train_templates: list[FamilyBTemplate]
    val_templates: list[FamilyBTemplate]
    test_templates: list[FamilyBTemplate]


def build_family_b_suite(
    train_repeats_per_template: int = 3,
    val_repeats: int = 2,
    test_repeats: int = 2,
    scale: str = "base",
) -> FamilyBSuite:
    """Build a shared-distribution two-clue aggregation suite.

    Each task family contains four clue combinations:

    - clue_a_1 + clue_b_1 -> target_1
    - clue_a_1 + clue_b_2 -> target_2
    - clue_a_2 + clue_b_1 -> target_3
    - clue_a_2 + clue_b_2 -> target_4

    Correct prediction therefore depends on combining both earlier clues rather
    than using only one.
    """

    base_task_families = [
        {
            "clue_a": ["amber", "silver"],
            "clue_b": ["fox", "bird"],
            "targets": {
                ("amber", "fox"): "den",
                ("amber", "bird"): "nest",
                ("silver", "fox"): "burrow",
                ("silver", "bird"): "roost",
            },
        },
        {
            "clue_a": ["mossy", "golden"],
            "clue_b": ["frog", "mole"],
            "targets": {
                ("mossy", "frog"): "pond",
                ("mossy", "mole"): "tunnel",
                ("golden", "frog"): "marsh",
                ("golden", "mole"): "cavern",
            },
        },
        {
            "clue_a": ["crimson", "ivory"],
            "clue_b": ["horse", "pig"],
            "targets": {
                ("crimson", "horse"): "stable",
                ("crimson", "pig"): "sty",
                ("ivory", "horse"): "paddock",
                ("ivory", "pig"): "penyard",
            },
        },
        {
            "clue_a": ["cobalt", "scarlet"],
            "clue_b": ["duck", "owl"],
            "targets": {
                ("cobalt", "duck"): "lake",
                ("cobalt", "owl"): "tower",
                ("scarlet", "duck"): "lagoon",
                ("scarlet", "owl"): "perch",
            },
        },
        {
            "clue_a": ["windy", "shaded"],
            "clue_b": ["lion", "wolf"],
            "targets": {
                ("windy", "lion"): "cliffden",
                ("windy", "wolf"): "ridge",
                ("shaded", "lion"): "grotto",
                ("shaded", "wolf"): "thicket",
            },
        },
        {
            "clue_a": ["bright", "dim"],
            "clue_b": ["mouse", "snake"],
            "targets": {
                ("bright", "mouse"): "hole",
                ("bright", "snake"): "pit",
                ("dim", "mouse"): "hedge",
                ("dim", "snake"): "dune",
            },
        },
        {
            "clue_a": ["misty", "sunny"],
            "clue_b": ["deer", "crab"],
            "targets": {
                ("misty", "deer"): "meadow",
                ("misty", "crab"): "reef",
                ("sunny", "deer"): "grove",
                ("sunny", "crab"): "shore",
            },
        },
        {
            "clue_a": ["quiet", "noisy"],
            "clue_b": ["bat", "swan"],
            "targets": {
                ("quiet", "bat"): "cove",
                ("quiet", "swan"): "river",
                ("noisy", "bat"): "harbor",
                ("noisy", "swan"): "isle",
            },
        },
    ]

    stage1_extra_task_families = [
        {
            "clue_a": ["pearl", "charcoal"],
            "clue_b": ["goat", "eel"],
            "targets": {
                ("pearl", "goat"): "barn",
                ("pearl", "eel"): "trench",
                ("charcoal", "goat"): "corral",
                ("charcoal", "eel"): "delta",
            },
        },
        {
            "clue_a": ["frosty", "ember"],
            "clue_b": ["yak", "crow"],
            "targets": {
                ("frosty", "yak"): "igloo",
                ("frosty", "crow"): "fir",
                ("ember", "yak"): "hearth",
                ("ember", "crow"): "chimney",
            },
        },
        {
            "clue_a": ["glossy", "dusty"],
            "clue_b": ["seal", "hare"],
            "targets": {
                ("glossy", "seal"): "bay",
                ("glossy", "hare"): "warren",
                ("dusty", "seal"): "inlet",
                ("dusty", "hare"): "scrub",
            },
        },
        {
            "clue_a": ["narrow", "broad"],
            "clue_b": ["ram", "tern"],
            "targets": {
                ("narrow", "ram"): "crag",
                ("narrow", "tern"): "jetty",
                ("broad", "ram"): "plateau",
                ("broad", "tern"): "sandbar",
            },
        },
        {
            "clue_a": ["verdant", "ashen"],
            "clue_b": ["boar", "loon"],
            "targets": {
                ("verdant", "boar"): "bramble",
                ("verdant", "loon"): "mere",
                ("ashen", "boar"): "quarry",
                ("ashen", "loon"): "sluice",
            },
        },
        {
            "clue_a": ["tidy", "wild"],
            "clue_b": ["otter", "ibis"],
            "targets": {
                ("tidy", "otter"): "canal",
                ("tidy", "ibis"): "rookery",
                ("wild", "otter"): "rapid",
                ("wild", "ibis"): "estuary",
            },
        },
        {
            "clue_a": ["opal", "rust"],
            "clue_b": ["lynx", "finch"],
            "targets": {
                ("opal", "lynx"): "ledge",
                ("opal", "finch"): "aviary",
                ("rust", "lynx"): "ravine",
                ("rust", "finch"): "hedgerow",
            },
        },
        {
            "clue_a": ["calm", "stormy"],
            "clue_b": ["mink", "gull"],
            "targets": {
                ("calm", "mink"): "lock",
                ("calm", "gull"): "pier",
                ("stormy", "mink"): "torrent",
                ("stormy", "gull"): "breakwater",
            },
        },
    ]

    if scale == "base":
        task_families = base_task_families
    elif scale == "stage1":
        task_families = base_task_families + stage1_extra_task_families
    else:
        raise ValueError(f"Unsupported Family B scale: {scale}")

    train_templates = [
        FamilyBTemplate("train_template_1", "rested", "on", "the"),
        FamilyBTemplate("train_template_2", "waited", "near", "a"),
        FamilyBTemplate("train_template_3", "slept", "beside", "the"),
        FamilyBTemplate("train_template_4", "stayed", "by", "a"),
    ]
    val_templates = [
        FamilyBTemplate("val_template_1", "rested", "near", "a"),
        FamilyBTemplate("val_template_2", "slept", "on", "the"),
    ]
    test_templates = [
        FamilyBTemplate("test_template_1", "waited", "on", "the"),
        FamilyBTemplate("test_template_2", "stayed", "near", "a"),
    ]

    shared_tokens = [
        "<bos>",
        ".",
        "the",
        "a",
        "rested",
        "waited",
        "slept",
        "stayed",
        "on",
        "near",
        "beside",
        "by",
    ]

    all_clue_a_tokens: list[str] = []
    all_clue_b_tokens: list[str] = []
    all_target_tokens: list[str] = []
    train_corpus_tokens: list[str] = []
    val_corpus_tokens: list[str] = []
    test_corpus_tokens: list[str] = []
    eval_cases: list[FamilyBEvalCase] = []
    task_ids: list[str] = []

    for index, family in enumerate(task_families, start=1):
        task_id = f"family_b_task_{index}"
        task_ids.append(task_id)
        clue_a_tokens = family["clue_a"]
        clue_b_tokens = family["clue_b"]
        targets = family["targets"]
        all_clue_a_tokens.extend(clue_a_tokens)
        all_clue_b_tokens.extend(clue_b_tokens)
        all_target_tokens.extend(targets.values())
        candidate_tokens = [targets[key] for key in targets]

        combinations = [
            (clue_a, clue_b, targets[(clue_a, clue_b)])
            for clue_a in clue_a_tokens
            for clue_b in clue_b_tokens
        ]

        for template in train_templates:
            for _ in range(train_repeats_per_template):
                for clue_a, clue_b, target in combinations:
                    train_corpus_tokens.extend(
                        [
                            "<bos>",
                            "the",
                            clue_a,
                            clue_b,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                            target,
                            ".",
                        ]
                    )

        for template in val_templates:
            for _ in range(val_repeats):
                for clue_a, clue_b, target in combinations:
                    val_corpus_tokens.extend(
                        [
                            "<bos>",
                            "the",
                            clue_a,
                            clue_b,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                            target,
                            ".",
                        ]
                    )

        for template in test_templates:
            for _ in range(test_repeats):
                for clue_a, clue_b, target in combinations:
                    test_corpus_tokens.extend(
                        [
                            "<bos>",
                            "the",
                            clue_a,
                            clue_b,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                            target,
                            ".",
                        ]
                    )

        for template in test_templates:
            for clue_a, clue_b, target in combinations:
                eval_cases.append(
                    FamilyBEvalCase(
                        task_id=task_id,
                        template_id=template.template_id,
                        case_id=f"{template.template_id}:{clue_a}_{clue_b}_to_{target}",
                        clue_a_token=clue_a,
                        clue_b_token=clue_b,
                        target_token=target,
                        candidate_tokens=candidate_tokens,
                        prompt_tokens=[
                            "<bos>",
                            "the",
                            clue_a,
                            clue_b,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                        ],
                    )
                )

    vocab_tokens = (
        shared_tokens
        + sorted(set(all_clue_a_tokens))
        + sorted(set(all_clue_b_tokens))
        + sorted(set(all_target_tokens))
    )

    suite_name = (
        "family_b_two_clue_aggregation"
        if scale == "base"
        else f"family_b_two_clue_aggregation_{scale}"
    )
    suite_description = (
        "A shared-distribution synthetic suite where the correct next token "
        "depends on combining two earlier clues, evaluated under held-out "
        "template combinations built from the same token inventory."
        if scale == "base"
        else "A shared-distribution synthetic suite where the correct next token "
        "depends on combining two earlier clues, evaluated under held-out "
        "template combinations built from the same token inventory, using an expanded task-family set."
    )

    return FamilyBSuite(
        name=suite_name,
        description=suite_description,
        vocab_tokens=vocab_tokens,
        train_corpus_tokens=train_corpus_tokens,
        val_corpus_tokens=val_corpus_tokens,
        test_corpus_tokens=test_corpus_tokens,
        eval_cases=eval_cases,
        task_ids=task_ids,
        train_templates=train_templates,
        val_templates=val_templates,
        test_templates=test_templates,
    )
