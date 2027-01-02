# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the PR description checker against the repository's template."""

import json
from pathlib import Path

import pytest
from check_pr_description import (
    OVERVIEW_HEADING,
    PRBodyLoadError,
    PRDescriptionError,
    PREvent,
    Template,
    check_pr_description,
    load_pr_event,
    load_template,
    overview_content,
)

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "PULL_REQUEST_TEMPLATE.md"


def _template() -> Template:
    return load_template(TEMPLATE)


def _filled_checklist(
    template: Template,
    section: str,
    *,
    checked: bool = True,
    drop_indices: tuple[int, ...] = (),
) -> str:
    mark = "x" if checked else " "
    return "\n".join(
        f"- [{mark}] {item.text}"
        for idx, item in enumerate(template.checklist_items[section])
        if idx not in drop_indices
    )


def _body(
    template: Template,
    overview: str = "Closes the reward loop.",
    drop: tuple[str, ...] = (),
    *,
    checked: bool = True,
    section_overrides: dict[str, str] | None = None,
) -> str:
    """Build a valid PR body with filled checklists and ``N/A`` in non-checklist sections."""
    overrides = section_overrides or {}
    sections = []
    for index, title in enumerate(template.section_titles):
        if title in drop:
            continue
        if title in overrides:
            content = overrides[title]
        elif index == 0:
            content = overview
        elif title in template.checklist_items:
            content = _filled_checklist(template, title, checked=checked)
        else:
            content = "N/A"
        sections.append(f"### {title}\n\n{content}")
    return "\n\n".join(sections) + "\n"


def test_template_loads_its_parts() -> None:
    template = _template()
    assert template.section_titles[0] == OVERVIEW_HEADING.removeprefix("### ")
    assert "Test" in template.section_titles
    assert any(line.startswith("> Add **concise** overview") for line in template.text)
    assert list(template.checklist_items) == ["Checklist"]
    assert len(template.checklist_items["Checklist"]) == 6
    assert not any("<!--" in line or "-->" in line for line in template.text)


def test_empty_body_fails() -> None:
    with pytest.raises(PRDescriptionError, match="empty"):
        check_pr_description("", _template())


@pytest.mark.parametrize("section", ["Test", "API and Usage Example", "Design & Code Changes", "Checklist"])
def test_a_dropped_template_section_fails_by_name(section: str) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match=f"drops template sections: {section}"):
        check_pr_description(_body(template, drop=(section,)), template)


def test_a_body_without_the_overview_heading_fails() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="drops template sections: What does this PR do"):
        check_pr_description(_body(template, drop=("What does this PR do?",)), template)


def test_a_renamed_section_fails() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="drops template sections: Test"):
        check_pr_description(_body(template).replace("### Test", "### Results"), template)


def test_closing_hashes_on_every_heading_pass() -> None:
    template = _template()
    body = "\n".join(f"{line} ###" if line.startswith("### ") else line for line in _body(template).splitlines())
    check_pr_description(body, template)
    assert overview_content(body, template) == ["Closes the reward loop."]


def test_valid_ready_body_passes() -> None:
    template = _template()
    check_pr_description(_body(template), template)


@pytest.mark.parametrize("is_draft", [False, True])
def test_checklist_sections_with_na_only_fail(is_draft: bool) -> None:
    template = _template()
    body = _body(template, section_overrides={"Checklist": "N/A"})
    with pytest.raises(PRDescriptionError, match="Missing template checklist items"):
        check_pr_description(body, template, is_draft=is_draft)


def test_placeholder_only_overview_fails() -> None:
    template = _template()
    placeholder = next(line for line in template.text if line.startswith("> Add **concise** overview"))
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(_body(template, overview=placeholder), template)


@pytest.mark.parametrize("is_draft", [False, True])
def test_the_untouched_template_fails(is_draft: bool) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(TEMPLATE.read_text(encoding="utf-8"), template, is_draft=is_draft)


def test_subsection_inside_the_overview_passes() -> None:
    template = _template()
    body = _body(template, overview="#### Summary\n\nFixes rollout recovery.")
    check_pr_description(body, template)
    assert overview_content(body, template) == ["#### Summary", "Fixes rollout recovery."]


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("drop_idx", [0, 1, 2, 3, 4, 5])
def test_dropped_checklist_item_fails_for_ready_and_draft(drop_idx: int, is_draft: bool) -> None:
    template = _template()
    dropped = template.checklist_items["Checklist"][drop_idx].text
    body = _body(
        template,
        checked=not is_draft,
        section_overrides={
            "Checklist": _filled_checklist(template, "Checklist", checked=not is_draft, drop_indices=(drop_idx,))
        },
    )
    with pytest.raises(PRDescriptionError, match="Missing template checklist items") as exc_info:
        check_pr_description(body, template, is_draft=is_draft)
    assert dropped in str(exc_info.value)


@pytest.mark.parametrize("is_draft", [False, True])
def test_rewritten_checklist_items_fail(is_draft: bool) -> None:
    template = _template()
    body = _body(
        template,
        section_overrides={
            "Checklist": (
                "- [x] The human submitter reviewed the code and ran relevant tests.\n"
                "- [x] AI assisted with implementation."
            )
        },
    )
    with pytest.raises(PRDescriptionError, match="Missing template checklist items in '### Checklist'"):
        check_pr_description(body, template, is_draft=is_draft)


def test_unchecked_items_fail_on_ready_but_pass_on_draft() -> None:
    template = _template()
    body = _body(template, checked=False)
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Unchecked checklist items"):
        check_pr_description(body, template, is_draft=False)


def test_extra_unchecked_checkbox_in_checklist_section_fails_on_ready_only() -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + "\n- [ ] Finish GPU smoke run."
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Finish GPU smoke run"):
        check_pr_description(body, template, is_draft=False)


def test_unchecked_sub_checkbox_in_checklist_fails_on_ready_only() -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + "\n  - [ ] ruff still failing"
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="ruff still failing"):
        check_pr_description(body, template, is_draft=False)


def test_unchecked_checkbox_outside_checklist_sections_is_allowed() -> None:
    template = _template()
    body = _body(template, section_overrides={"Test": "- [ ] Known gap: awaiting 8-GPU convergence run."})
    check_pr_description(body, template, is_draft=False)


def test_higher_level_heading_terminates_checklist_and_overview_sections() -> None:
    template = _template()
    body = _body(template) + "\n## Follow-up\n\n- [ ] Next PR task\n"
    check_pr_description(body, template, is_draft=False)

    placeholder = next(line for line in template.text if line.startswith("> Add **concise** overview"))
    overview_then_h2 = _body(template, overview=f"{placeholder}\n\n## Notes\n\nSeparate top-level section.")
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(overview_then_h2, template, is_draft=False)


def test_checklist_accepts_link_stripped_notes_uppercase_x_and_sub_bullets() -> None:
    template = _template()
    checklist = "\n".join(
        [
            "- [x] Read the Contribute Guide.",
            "- [X] Searched for duplicate open PRs.",
            "  - https://github.com/verl-project/verl-omni/pulls?q=is%3Apr+is%3Aopen+template",
            "- [x] Pre-commit checks passed (all hooks green).",
            "- [x] Human submitter reviewed every changed line and owns this PR.",
            "- [x] Disclosed AI assistance in this PR, if used.",
            "  - Antigravity helped write the checker and unit tests.",
            "- [X] AI-assisted comments, replies, and reviews will be disclosed.",
        ]
    )
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=False)


def test_fenced_code_blocks_do_not_satisfy_sections_or_checklists() -> None:
    template = _template()
    fenced_checklist = "```markdown\n" + _filled_checklist(template, "Checklist") + "\n```"
    body = _body(template, section_overrides={"Checklist": fenced_checklist})
    with pytest.raises(PRDescriptionError, match="Missing template checklist items in '### Checklist'"):
        check_pr_description(body, template)

    fenced_section = _body(template, drop=("Test",)) + "\n```markdown\n### Test\n\nN/A\n```\n"
    with pytest.raises(PRDescriptionError, match="drops template sections: Test"):
        check_pr_description(fenced_section, template)


def test_wrapped_checklist_item_matches_anchor_while_keeping_nested_bullets_separate() -> None:
    template = _template()
    checklist = "\n".join(
        [
            "- [x] Read the [Contribute Guide](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md).",
            "- [x] Searched for duplicate\n  open PRs.",
            "- [x] [Pre-commit checks](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md) passed.",
            "- [x] Human submitter reviewed every\n  changed line and owns this PR.\n  - Reviewed locally.",
            "- [x] Disclosed AI assistance in this PR,\n  if used.",
            "- [x] AI-assisted comments, replies,\n  and reviews will be disclosed.",
        ]
    )
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=False)

    unchecked_nested = checklist.replace("  - Reviewed locally.", "  - [ ] Still reviewing.")
    with pytest.raises(PRDescriptionError, match="Still reviewing"):
        check_pr_description(
            _body(template, section_overrides={"Checklist": unchecked_nested}), template, is_draft=False
        )


@pytest.mark.parametrize("indent", ["  ", "    "])
def test_unchecked_task_nested_under_ordinary_bullet_fails_on_ready_only(indent: str) -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + f"\n- Follow-up work\n{indent}- [ ] Finish smoke test"
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Finish smoke test"):
        check_pr_description(body, template, is_draft=False)


@pytest.mark.parametrize("prefix", ["1. Additional notes.", "1. [x] Note task"])
def test_two_space_sibling_checklist_after_numbered_item_passes_and_deeper_child_fails(prefix: str) -> None:
    template = _template()
    indented_checklist = "\n".join(f"  {line}" for line in _filled_checklist(template, "Checklist").splitlines())
    sibling_body = _body(template, section_overrides={"Checklist": f"{prefix}\n\n{indented_checklist}"})
    check_pr_description(sibling_body, template, is_draft=False)

    nested_unchecked = _filled_checklist(template, "Checklist") + f"\n{prefix}\n   - [ ] Finish smoke test"
    nested_body = _body(template, section_overrides={"Checklist": nested_unchecked})
    check_pr_description(nested_body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Finish smoke test"):
        check_pr_description(nested_body, template, is_draft=False)


@pytest.mark.parametrize("blank_bullet", ["-    ", "1.   <!-- note -->"])
def test_blank_bullet_with_trailing_spaces_catches_nested_unchecked_task(blank_bullet: str) -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + f"\n{blank_bullet}\n    - [ ] Finish smoke test"
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Finish smoke test"):
        check_pr_description(body, template, is_draft=False)


@pytest.mark.parametrize("task_line", ["1. [ ] Finish smoke test.", "  1) [ ] Finish smoke test."])
def test_numbered_unchecked_tasks_fail_on_ready_only(task_line: str) -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + f"\n{task_line}"
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Finish smoke test"):
        check_pr_description(body, template, is_draft=False)


def test_html_comments_are_ignored_while_preserving_inline_and_fenced_code() -> None:
    template = _template()
    hidden_reminder = _filled_checklist(template, "Checklist") + "\n<!--\n- [ ] Old reminder\n-->"
    check_pr_description(_body(template, section_overrides={"Checklist": hidden_reminder}), template, is_draft=False)

    commented_checklist = "<!--\n" + _filled_checklist(template, "Checklist") + "\n-->"
    with pytest.raises(PRDescriptionError, match="Missing template checklist items in '### Checklist'"):
        check_pr_description(_body(template, section_overrides={"Checklist": commented_checklist}), template)

    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(_body(template, overview="<!-- TODO -->"), template, is_draft=False)

    inline_code_checklist = _filled_checklist(template, "Checklist").replace(
        "Disclosed AI assistance in this PR, if used.",
        r"Disclosed AI assistance in this PR, if used (handled \` and `<!--` markup).",
    )
    check_pr_description(
        _body(template, section_overrides={"Checklist": inline_code_checklist}), template, is_draft=False
    )

    fenced_comment_start = _body(
        template,
        section_overrides={"Test": "```html\n<!-- unclosed inside fence\n```"},
    )
    check_pr_description(fenced_comment_start, template, is_draft=False)


def test_duplicate_item_cannot_hide_unchecked_copy() -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + "\n- [ ] Pre-commit checks passed."
    body = _body(template, section_overrides={"Checklist": checklist})
    with pytest.raises(PRDescriptionError, match="Unchecked checklist items"):
        check_pr_description(body, template, is_draft=False)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"pull_request": {"body": "hello", "draft": False}}, PREvent("hello", False)),
        ({"pull_request": {"body": "wip", "draft": True}}, PREvent("wip", True)),
        ({"pull_request": {"body": None}}, PREvent("", False)),
    ],
)
def test_load_pr_event_reads_body_and_draft_flag(tmp_path: Path, payload: dict, expected: PREvent) -> None:
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(payload), encoding="utf-8")
    assert load_pr_event(event_file) == expected


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({}, "pull_request"),
        ({"pull_request": {"body": 0}}, "body"),
        ({"pull_request": {"body": []}}, "body"),
        ({"pull_request": {"body": "", "draft": "false"}}, "draft"),
    ],
)
def test_load_pr_event_rejects_malformed_payload(tmp_path: Path, payload: dict, match: str) -> None:
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PRBodyLoadError, match=match):
        load_pr_event(event_file)
