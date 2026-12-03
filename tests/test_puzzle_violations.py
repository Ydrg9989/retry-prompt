"""The rule checker behind E36's feedback: violated statements and clues, with hand-worked expected values."""

from __future__ import annotations

import json

import pytest

from retry_prompt import puzzle_kk as kk
from retry_prompt import puzzle_zebra as zebra
from retry_prompt.puzzle_clues import kk_violations, violations, zebra_violations

KK = (
    "You meet 3 inhabitants: Alice, Bob, Carol.\n"
    'Alice says: "(Bob is a knave or Carol is a knight)."\n'
    'Bob says: "it is not the case that Alice is a knight."\n'
    'Carol says: "(Alice is a knight if and only if (Bob is a knight and Alice is a knave))."\n'
    "Determine who is a knight and who is a knave."
)


def test_kk_names_the_speakers_whose_statement_contradicts_their_role():
    # Alice knight, Bob knave, Carol knave. Alice: "Bob knave or Carol knight" is true, a knight may say it.
    # Bob: "not (Alice knight)" is false, a knave may say it. Carol: "Alice knight iff (Bob knight and Alice knave)"
    # is "true iff false" = false, a knave may say it. Nothing is violated.
    assert kk_violations(KK, {"Alice": "knight", "Bob": "knave", "Carol": "knave"}) == []
    # All knights. Alice's statement is true (fine). Bob's "not (Alice knight)" is false, but Bob is a knight.
    # Carol's "true iff (true and false)" is false, but Carol is a knight.
    assert kk_violations(KK, {"Alice": "knight", "Bob": "knight", "Carol": "knight"}) == [
        "the statement of Bob",
        "the statement of Carol",
    ]
    # Alice knave, Bob knight, Carol knight: Alice's "Bob knave or Carol knight" is true, but Alice is a knave.
    # Bob's "not (Alice knight)" is true (fine). Carol's "false iff (true and true)" is false, but Carol is a knight.
    assert kk_violations(KK, {"Alice": "knave", "Bob": "knight", "Carol": "knight"}) == [
        "the statement of Alice",
        "the statement of Carol",
    ]


ZEBRA = (
    "There are 3 houses in a row.\nClues:\n"
    "1. House 2 has the pet cat.\n"
    "2. The house with the color red also has the pet dog.\n"
    "3. The house with the color red is immediately to the left of the house with the color blue.\n"
    "4. The house with the pet fish is next to the house with the color red.\n"
    "5. The house with the color green does not have the pet cat.\n"
    'Give the full assignment as a JSON object of the form {"house_1": {"color": ..., "pet": ...}, ...}.'
)


def _grid(colors: str, pets: str) -> dict:
    return {f"house_{i + 1}": {"color": c, "pet": p} for i, (c, p) in enumerate(zip(colors.split(), pets.split(), strict=True))}  # fmt: skip


def test_zebra_lists_the_violated_clues_by_number():
    # red-dog | blue-cat | green-fish: cat in house 2 (1), red has dog (2), red left of blue (3),
    # fish (house 3) is not next to red (house 1): clue 4 fails; green has fish, not cat (5).
    assert zebra_violations(ZEBRA, _grid("red blue green", "dog cat fish")) == ["clue 4"]
    # green-fish | red-cat | blue-dog: cat in house 2 (1 holds); red has cat, not dog (2 fails); red (2) left of
    # blue (3) holds; fish (1) next to red (2) holds; green has fish (5 holds).
    assert zebra_violations(ZEBRA, _grid("green red blue", "fish cat dog")) == ["clue 2"]
    # blue-fish | green-cat | red-dog: clue 1 holds; red has dog (2 holds); red (3) is not left of blue (1): 3 fails;
    # fish (1) is not next to red (3): 4 fails; green has the cat: 5 fails.
    assert zebra_violations(ZEBRA, _grid("blue green red", "fish cat dog")) == ["clue 3", "clue 4", "clue 5"]


def test_zebra_counts_a_clue_about_an_unplaced_value_as_violated():
    grid = _grid("red blue green", "dog cat cat")  # no fish anywhere: clue 4 cannot hold
    assert zebra_violations(ZEBRA, grid) == ["clue 4", "clue 5"]


@pytest.mark.parametrize("seed", [1000000, 1000001, 1000002, 1000003])
def test_gold_violates_nothing_and_a_changed_answer_violates_something(seed):
    k = kk.generate(seed)
    assert violations(k, k.gold) == []
    roles = json.loads(k.gold)
    first = next(iter(roles))
    roles[first] = "knave" if roles[first] == "knight" else "knight"
    assert violations(k, json.dumps(roles)) != []  # the solution is unique
    z = zebra.generate(seed, n_range=(5, 5))
    assert violations(z, z.gold) == []
    grid = json.loads(z.gold)
    grid["house_1"], grid["house_2"] = grid["house_2"], grid["house_1"]
    assert violations(z, json.dumps(grid)) != []


def test_an_answer_the_rules_cannot_be_checked_on_is_an_error():
    with pytest.raises(ValueError, match="knight/knave role"):
        kk_violations(KK, {"Alice": "knight", "Bob": "maybe", "Carol": "knave"})
    with pytest.raises(ValueError, match="knight/knave role"):
        kk_violations(KK, {"Alice": "knight"})
    with pytest.raises(ValueError, match="grid of houses"):
        zebra_violations(ZEBRA, {"house_1": "red dog"})
