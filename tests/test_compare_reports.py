import pytest

from training.compare_reports import compare


def _case(identifier: str, tool: str, correct: bool) -> dict:
    return {
        "id": identifier, "expected_tool": tool, "expected_arguments": {},
        "tool_correct": correct, "arguments_correct": correct,
    }


def test_candidate_must_improve_on_same_held_out_cases() -> None:
    baseline = {"cases": [_case("a", "read_file", True), _case("b", "open_item", False)]}
    candidate = {"cases": [_case("a", "read_file", True), _case("b", "open_item", True)]}

    assert compare(baseline, candidate) == (True, [])


def test_per_tool_regression_blocks_candidate_even_with_higher_total() -> None:
    baseline = {"cases": [
        _case("a", "read_file", True),
        _case("b", "open_item", False),
        _case("c", "open_item", False),
    ]}
    candidate = {"cases": [
        _case("a", "read_file", False),
        _case("b", "open_item", True),
        _case("c", "open_item", True),
    ]}

    eligible, reasons = compare(baseline, candidate)

    assert not eligible
    assert "read_file accuracy regressed" in reasons


def test_comparison_rejects_changed_labels() -> None:
    baseline = {"cases": [_case("a", "read_file", True)]}
    candidate = {"cases": [_case("a", "open_item", True)]}

    with pytest.raises(ValueError, match="label changed"):
        compare(baseline, candidate)


def test_new_evaluation_response_errors_block_candidate() -> None:
    baseline = {"cases": [
        _case("a", "read_file", False),
        _case("b", "open_item", False),
    ]}
    candidate = {"cases": [
        _case("a", "read_file", True),
        {**_case("b", "open_item", False), "error": "Evaluation request failed"},
    ]}

    eligible, reasons = compare(baseline, candidate)

    assert not eligible
    assert "evaluation response errors increased" in reasons
    assert "new evaluation response errors: b" in reasons


def test_error_moving_to_a_different_case_blocks_candidate() -> None:
    baseline = {"cases": [
        {**_case("a", "read_file", False), "error": "timeout"},
        _case("b", "open_item", False),
        _case("c", "open_item", False),
    ]}
    candidate = {"cases": [
        _case("a", "read_file", True),
        {**_case("b", "open_item", False), "error": "invalid response"},
        _case("c", "open_item", True),
    ]}

    eligible, reasons = compare(baseline, candidate)

    assert not eligible
    assert "evaluation response errors increased" not in reasons
    assert "new evaluation response errors: b" in reasons


def test_comparison_rejects_changed_evaluation_input() -> None:
    baseline = {"cases": [{**_case("a", "read_file", True), "case_fingerprint": "a" * 64}]}
    candidate = {"cases": [{**_case("a", "read_file", True), "case_fingerprint": "b" * 64}]}

    with pytest.raises(ValueError, match="held-out input changed"):
        compare(baseline, candidate)


def test_comparison_rejects_tampered_report_summary() -> None:
    baseline = {
        "total": 1, "tool_correct": 1, "arguments_correct": 1,
        "cases": [_case("a", "read_file", True)],
    }
    candidate = {
        "total": 1, "tool_correct": 1, "arguments_correct": 1,
        "cases": [_case("a", "read_file", False)],
    }

    with pytest.raises(ValueError, match="tool_correct does not match its cases"):
        compare(baseline, candidate)


def test_comparison_rejects_impossible_case_scores() -> None:
    baseline = {"cases": [{
        **_case("a", "read_file", True), "tool_correct": False,
    }]}
    candidate = {"cases": [_case("a", "read_file", True)]}

    with pytest.raises(ValueError, match="correct arguments with the wrong tool"):
        compare(baseline, candidate)


def test_comparison_rejects_correct_score_with_response_error() -> None:
    baseline = {"cases": [{**_case("a", "read_file", True), "error": "timeout"}]}
    candidate = {"cases": [_case("a", "read_file", True)]}

    with pytest.raises(ValueError, match="has an error but is scored correct"):
        compare(baseline, candidate)


def test_comparison_rejects_different_dataset_digests() -> None:
    baseline = {"dataset_digest": "a" * 64, "cases": [_case("a", "read_file", False)]}
    candidate = {"dataset_digest": "b" * 64, "cases": [_case("a", "read_file", True)]}

    with pytest.raises(ValueError, match="different evaluation datasets"):
        compare(baseline, candidate)


def test_comparison_rejects_invalid_report_version() -> None:
    baseline = {"report_version": 2, "cases": [_case("a", "read_file", False)]}
    candidate = {"report_version": 1, "cases": [_case("a", "read_file", True)]}

    with pytest.raises(ValueError, match="unsupported evaluation report version"):
        compare(baseline, candidate)


def _write(path, report: dict) -> str:
    import json

    path.write_text(json.dumps(report))
    return str(path)


def test_cli_reports_an_improved_candidate(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys) -> None:
    from training.compare_reports import main

    baseline = _write(tmp_path / "base.json", {"cases": [_case("a", "read_file", False)]})
    candidate = _write(tmp_path / "cand.json", {"cases": [_case("a", "read_file", True)]})
    monkeypatch.setattr("sys.argv", ["compare_reports", baseline, candidate])

    main()

    assert "Candidate improved" in capsys.readouterr().out


def test_cli_exits_nonzero_for_a_regressed_candidate(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys) -> None:
    from training.compare_reports import main

    baseline = _write(tmp_path / "base.json", {"cases": [_case("a", "read_file", True)]})
    candidate = _write(tmp_path / "cand.json", {"cases": [_case("a", "read_file", False)]})
    monkeypatch.setattr("sys.argv", ["compare_reports", baseline, candidate])

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == 1
    assert "Candidate is not ready" in capsys.readouterr().out


def test_cli_rejects_unreadable_and_invalid_reports(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from training.compare_reports import main

    good = _write(tmp_path / "good.json", {"cases": [_case("a", "read_file", True)]})
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")

    for baseline in (str(tmp_path / "missing.json"), str(broken)):
        monkeypatch.setattr("sys.argv", ["compare_reports", baseline, good])
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 2


DIGEST = "a" * 64


def _report(*cases: dict, **extra) -> dict:
    return {"cases": list(cases), **extra}


@pytest.mark.parametrize(
    ("report", "message"),
    [
        (_report(_case("a", "t", True), report_version=2), "unsupported evaluation report version"),
        (_report(_case("a", "t", True), dataset_digest="XYZ"), "invalid dataset digest"),
        (_report(_case("a", "t", True), dataset_digest="A" * 64), "invalid dataset digest"),
        ({"cases": []}, "must contain cases"),
        ({"cases": "nope"}, "must contain cases"),
        (_report({"expected_tool": "t"}), "no valid id"),
        (_report(_case("a", "t", True), _case("a", "t", False)), "duplicate evaluation id: a"),
        (_report({**_case("a", "t", True), "tool_correct": "yes"}), "lacks correctness scores"),
        (_report({**_case("a", "t", True), "tool_correct": False}), "correct arguments with the wrong tool"),
        (_report({**_case("a", "t", True), "error": "boom"}), "has an error but is scored correct"),
        (_report(_case("a", "t", True), total=1), "incomplete score summary"),
        (_report(_case("a", "t", True), total=2, tool_correct=1, arguments_correct=1), "total does not match its cases"),
        (_report(_case("a", "t", True), total=1, tool_correct=0, arguments_correct=1), "tool_correct does not match"),
    ],
)
def test_malformed_reports_are_rejected(report: dict, message: str) -> None:
    good = _report(_case("a", "t", True))

    with pytest.raises(ValueError, match=message):
        compare(good, report)


@pytest.mark.parametrize(
    ("baseline", "candidate", "message"),
    [
        (_report(_case("a", "t", True), dataset_digest=DIGEST), _report(_case("a", "t", True)), "digest is missing"),
        (_report(_case("a", "t", True)), _report(_case("a", "t", True), dataset_digest=DIGEST), "digest is missing"),
        (
            _report(_case("a", "t", True), dataset_digest=DIGEST),
            _report(_case("a", "t", True), dataset_digest="b" * 64),
            "different evaluation datasets",
        ),
        (_report(_case("a", "t", True)), _report(_case("b", "t", True)), "same held-out case ids"),
        (
            _report({**_case("a", "t", True), "case_fingerprint": "a" * 64}),
            _report(_case("a", "t", True)),
            "fingerprint missing for a",
        ),
        (
            _report({**_case("a", "t", True), "case_fingerprint": "a" * 64}),
            _report({**_case("a", "t", True), "case_fingerprint": 5}),
            "fingerprint is invalid for a",
        ),
        (
            _report({**_case("a", "t", True), "case_fingerprint": "a" * 64}),
            _report({**_case("a", "t", True), "case_fingerprint": "b" * 64}),
            "held-out input changed for a",
        ),
    ],
)
def test_reports_must_describe_the_same_held_out_inputs(
    baseline: dict, candidate: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compare(baseline, candidate)


def test_new_response_errors_block_a_candidate_even_if_accuracy_rises() -> None:
    baseline = _report(_case("a", "t", False), _case("b", "t", False))
    failing = {**_case("a", "t", False), "error": "timeout"}
    candidate = _report(failing, _case("b", "t", True))

    eligible, reasons = compare(baseline, candidate)

    assert not eligible
    assert "evaluation response errors increased" in reasons
    assert "new evaluation response errors: a" in reasons


def test_no_improvement_or_choice_regression_is_reported() -> None:
    same = _report(_case("a", "t", True))
    assert compare(same, same) == (False, ["full tool and argument accuracy did not improve"])

    baseline = _report(_case("a", "t", True), _case("b", "u", False))
    candidate = _report(
        {**_case("a", "t", False), "tool_correct": False},
        {**_case("b", "u", False), "tool_correct": True},
    )
    _, reasons = compare(baseline, candidate)
    assert "full tool and argument accuracy did not improve" in reasons
    assert "t accuracy regressed" in reasons


def test_behavior_flag_increase_blocks_candidate() -> None:
    baseline = {"cases": [
        {**_case("a", "read_file", False), "behavior": []},
        {**_case("device-b", "focus_app_window", False), "behavior": ["premature_stop"]},
    ]}
    candidate = {"cases": [
        {**_case("a", "read_file", True), "behavior": ["repeated_output"]},
        {**_case("device-b", "focus_app_window", False), "behavior": ["premature_stop"]},
    ]}

    eligible, reasons = compare(baseline, candidate)

    assert not eligible
    assert reasons == ["repeated output cases increased (0 -> 1)"]


def test_behavior_checks_are_skipped_when_a_report_lacks_flags() -> None:
    baseline = {"cases": [_case("a", "read_file", False)]}
    candidate = {"cases": [{**_case("a", "read_file", True), "behavior": ["invented_tool"]}]}

    assert compare(baseline, candidate) == (True, [])


def test_general_tool_check_compares_subset_totals() -> None:
    baseline = {"cases": [
        _case("a", "read_file", True), _case("b", "read_lines", False),
        _case("device-c", "focus_app_window", False), _case("device-d", "inspect_app_ui", False),
    ]}
    candidate = {"cases": [
        _case("a", "read_file", False), _case("b", "read_lines", True),
        _case("device-c", "focus_app_window", True), _case("device-d", "inspect_app_ui", True),
    ]}

    eligible, reasons = compare(baseline, candidate)

    assert not eligible
    assert "general-tool exact accuracy regressed" not in reasons
    assert "read_file accuracy regressed" in reasons
