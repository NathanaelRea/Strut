from textwrap import dedent

from scripts.check_workflow_scripts import REPO_ROOT, main


def _write_yaml(root, relative_path, source):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(source).lstrip("\n"), encoding="utf-8")


def test_checks_script_lines_and_reports_step_location(tmp_path, capsys):
    _write_yaml(
        tmp_path,
        ".github/workflows/fixture.yaml",
        r"""
        jobs:
          build:
            steps:
              - name: Three lines
                run: |
                  echo one
                  echo two
                  echo three
              - name: Folded command
                run: >-
                  echo
                  one
                  two
                  three
              - name: With a blank line
                run: |
                  echo one

                  echo two
                  echo three
              - uses: example/action@v1
                with:
                  run: "one\ntwo\nthree\nfour"
        """,
    )
    _write_yaml(
        tmp_path,
        ".github/actions/group/fixture/action.yml",
        r"""
        runs:
          using: composite
          steps:
            - name: Shared script
              shell: bash
              run: &commands "echo one\necho two\necho three\necho four"
            - id: aliased
              shell: bash
              run: *commands
        """,
    )

    assert main(tmp_path) == 1
    assert capsys.readouterr().err.splitlines() == [
        ".github/workflows/fixture.yaml:16: With a blank line: 4 lines (max 3)",
        ".github/actions/group/fixture/action.yml:6: Shared script: 4 lines (max 3)",
        ".github/actions/group/fixture/action.yml:9: aliased: 4 lines (max 3)",
    ]


def test_passes_for_short_scripts(tmp_path, capsys):
    _write_yaml(
        tmp_path,
        ".github/actions/fixture/action.yaml",
        """
        runs:
          using: composite
          steps:
            - shell: bash
              run: |-
                echo one

                echo three
            - shell: bash
              run: echo inline
        """,
    )

    assert main(tmp_path) == 0
    assert capsys.readouterr().err == ""


def test_repository_workflow_scripts_pass():
    assert main(REPO_ROOT) == 0
