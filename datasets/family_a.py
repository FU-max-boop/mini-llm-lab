from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FamilyAEvalCase:
    task_id: str
    template_id: str
    case_id: str
    clue_token: str
    target_token: str
    candidate_tokens: list[str]
    prompt_tokens: list[str]


@dataclass(frozen=True)
class FamilyATemplate:
    template_id: str
    verb_token: str
    prep_token: str
    article_token: str


@dataclass(frozen=True)
class FamilyASuite:
    name: str
    description: str
    vocab_tokens: list[str]
    train_corpus_tokens: list[str]
    val_corpus_tokens: list[str]
    test_corpus_tokens: list[str]
    eval_cases: list[FamilyAEvalCase]
    task_ids: list[str]
    train_templates: list[FamilyATemplate]
    val_templates: list[FamilyATemplate]
    test_templates: list[FamilyATemplate]


def build_family_a_suite(
    train_repeats_per_template: int = 4,
    val_repeats: int = 2,
    test_repeats: int = 2,
) -> FamilyASuite:
    """Build a shared-distribution earlier-clue disambiguation suite.

    The suite contains several two-way ambiguity tasks, but all of them are
    merged into one shared training distribution. Validation and test use
    held-out template combinations built from the same token inventory, so the
    protocol measures structured generalization rather than OOV behavior.
    """

    task_pair_families = [
        [("cat", "mat"), ("dog", "rug")],
        [("fox", "den"), ("bird", "nest")],
        [("cow", "barn"), ("goat", "pen")],
        [("ant", "hill"), ("bee", "hive")],
        [("frog", "pond"), ("mole", "burrow")],
        [("horse", "stable"), ("pig", "sty")],
        [("duck", "lake"), ("owl", "roost")],
        [("lion", "cave"), ("wolf", "lair")],
        [("mouse", "hole"), ("snake", "pit")],
        [("deer", "meadow"), ("crab", "shore")],
        [("bat", "cavern"), ("swan", "river")],
        [("hare", "field"), ("seal", "coast")],
    ]
    train_templates = [
        FamilyATemplate("train_template_1", "sat", "on", "the"),
        FamilyATemplate("train_template_2", "rested", "near", "a"),
        FamilyATemplate("train_template_3", "waited", "by", "the"),
        FamilyATemplate("train_template_4", "slept", "beside", "a"),
    ]
    val_templates = [
        FamilyATemplate("val_template_1", "sat", "near", "a"),
        FamilyATemplate("val_template_2", "waited", "on", "the"),
    ]
    test_templates = [
        FamilyATemplate("test_template_1", "rested", "on", "the"),
        FamilyATemplate("test_template_2", "slept", "by", "the"),
    ]
    shared_tokens = [
        "<bos>",
        ".",
        "the",
        "a",
        "sat",
        "rested",
        "waited",
        "slept",
        "on",
        "near",
        "by",
        "beside",
    ]
    all_clue_tokens: list[str] = []
    all_target_tokens: list[str] = []
    train_corpus_tokens: list[str] = []
    val_corpus_tokens: list[str] = []
    test_corpus_tokens: list[str] = []
    eval_cases: list[FamilyAEvalCase] = []
    task_ids: list[str] = []

    for index, clue_target_pairs in enumerate(task_pair_families, start=1):
        task_id = f"family_a_task_{index}"
        clue_tokens = [clue for clue, _ in clue_target_pairs]
        target_tokens = [target for _, target in clue_target_pairs]
        all_clue_tokens.extend(clue_tokens)
        all_target_tokens.extend(target_tokens)
        task_ids.append(task_id)
        for template in train_templates:
            for _ in range(train_repeats_per_template):
                for clue, target in clue_target_pairs:
                    train_corpus_tokens.extend(
                        [
                            "<bos>",
                            "the",
                            clue,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                            target,
                            ".",
                        ]
                    )

        for template in val_templates:
            for _ in range(val_repeats):
                for clue, target in clue_target_pairs:
                    val_corpus_tokens.extend(
                        [
                            "<bos>",
                            "the",
                            clue,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                            target,
                            ".",
                        ]
                    )

        for template in test_templates:
            for _ in range(test_repeats):
                for clue, target in clue_target_pairs:
                    test_corpus_tokens.extend(
                        [
                            "<bos>",
                            "the",
                            clue,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                            target,
                            ".",
                        ]
                    )

        for template in test_templates:
            for clue, target in clue_target_pairs:
                eval_cases.append(
                    FamilyAEvalCase(
                        task_id=task_id,
                        template_id=template.template_id,
                        case_id=f"{template.template_id}:{clue}_to_{target}",
                        clue_token=clue,
                        target_token=target,
                        candidate_tokens=target_tokens,
                        prompt_tokens=[
                            "<bos>",
                            "the",
                            clue,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                        ],
                    )
                )

    vocab_tokens = shared_tokens + sorted(set(all_clue_tokens)) + sorted(set(all_target_tokens))

    return FamilyASuite(
        name="family_a_earlier_clue_disambiguation",
        description=(
            "A small synthetic suite of two-way disambiguation tasks merged into one "
            "shared train distribution, with held-out validation and test template "
            "combinations built from the same token inventory."
        ),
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
