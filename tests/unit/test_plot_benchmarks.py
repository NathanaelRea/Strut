import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PLOT_BENCHMARKS_PATH = REPO_ROOT / "scripts" / "plot_markdown_benchmarks.py"
PLOT_PDF_BENCHMARKS_PATH = REPO_ROOT / "scripts" / "plot_benchmarks.py"
SCRIPTS_DIR = str(REPO_ROOT / "scripts")


def _load_plot_benchmarks_module():
    module_name = "strut_plot_markdown_benchmarks_test_module"
    if SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SCRIPTS_DIR)
    spec = importlib.util.spec_from_file_location(module_name, PLOT_BENCHMARKS_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


plot_benchmarks = _load_plot_benchmarks_module()


def _load_plot_pdf_benchmarks_module():
    module_name = "strut_plot_benchmarks_test_module"
    if SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SCRIPTS_DIR)
    spec = importlib.util.spec_from_file_location(module_name, PLOT_PDF_BENCHMARKS_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


plot_pdf_benchmarks = _load_plot_pdf_benchmarks_module()


def test_write_opensees_examples_markdown_groups_examples_by_opensees_time(
    tmp_path: Path, monkeypatch
):
    # These fixtures time in milliseconds; keep them above the cutoff.
    monkeypatch.setattr(plot_benchmarks, "MIN_PUBLISHED_SECONDS", 0.010)
    summary_path = tmp_path / "summary.json"
    output_path = tmp_path / "benchmark-large-cases.md"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-03-09T12:00:00Z",
                "cases": [
                    {
                        "name": "bench_ex5_frame2d_analyze_static_push",
                        "size": "large",
                        "opensees": {"median_s": 4.0},
                        "openseesmp": {"median_s": 3.25},
                        "strut": {"median_s": 2.5},
                    },
                    {
                        "name": "opensees_example_ex50_frame2d_analyze_static_cycle",
                        "size": "medium",
                        "opensees": {"median_s": 3.0},
                        "openseesmp": {"median_s": 2.25},
                        "strut": {"median_s": 1.5},
                    },
                    {
                        "name": "opensees_example_ex50_frame2d_analyze_static_push",
                        "size": "medium",
                        "opensees": {"median_s": 3.5},
                        "openseesmp": {"median_s": 2.75},
                        "strut": {"median_s": 2.0},
                    },
                    {
                        "name": "cantilever_medium",
                        "size": "medium",
                        "opensees": {"median_s": 0.025},
                        "openseesmp": {"median_s": 0.02},
                        "strut": {"median_s": 0.015},
                    },
                    {
                        "name": "opensees_example_ex60_genericframe2d_analyze_dynamic_eq_uniform",
                        "size": "small",
                        "opensees": {"median_s": 7.5e-06},
                        "openseesmp": {"median_s": 6.125e-06},
                        "strut": {"median_s": 5.25e-06},
                    },
                    {
                        "name": "opensees_example_ex70_microframe_run_fast",
                        "size": "small",
                        "opensees": {"median_s": 7e-09},
                        "openseesmp": {"median_s": 5e-09},
                        "strut": {"median_s": 4e-09},
                    },
                    {
                        "name": "opensees_example_ex80_midframe_run_balanced",
                        "size": "small",
                        "opensees": {"median_s": 0.0025},
                        "openseesmp": {"median_s": 0.002},
                        "strut": {"median_s": 0.00175},
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = plot_benchmarks.write_opensees_examples_markdown(
        results_path=summary_path,
        output_path=output_path,
    )

    assert result == output_path
    text = output_path.read_text(encoding="utf-8")
    assert "# Benchmarks: Strut and OpenSees" in text
    assert "cantilever_medium" in text
    assert "bench_ex5" in text
    assert "4 of 4 cases have timings for both engines." in text
    assert "3 more cases ran under 10 ms on every engine and are left out" in text
    assert "| Validation suite, 4 comparable cases |" in text
    assert "#### Over one second" in text
    assert "#### Under one second" in text
    assert "Under 10 ms" not in text
    assert 'title "OpenSees examples manual: over one second"' in text
    assert "ex80_midframe_run_balanced" not in text
    assert "ex60_genericframe2d_analyze_dynamic_eq_uniform" not in text
    hidden = plot_benchmarks.HIDDEN_LABEL_CHAR
    assert f'x-axis ["{hidden}", "1", "{hidden * 2}", "{hidden * 3}", "2"]' in text
    assert 'y-axis "Wall time (s)" 0 --> 3.85' in text
    assert 'bar "opensees" [3.500, 0, 0, 3.000, 0]' in text
    assert 'bar "strut" [0, 2.000, 0, 0, 1.500]' in text
    assert "bar [0, 0, 0, 0, 0]" in text
    assert 'bar "openseesmp"' not in text
    assert "| # | Case | opensees | strut | Strut is |" in text
    assert (
        "| 1 | `ex50_frame2d_analyze_static_push` | 3.50 s | 2.00 s | 1.8x faster |"
        in text
    )
    assert (
        "| 2 | `ex50_frame2d_analyze_static_cycle` | 3.00 s | 1.50 s | 2.0x faster |"
        in text
    )


def test_write_opensees_examples_markdown_includes_mp_only_when_requested(
    tmp_path: Path,
):
    summary_path = tmp_path / "summary.json"
    output_path = tmp_path / "benchmark-large-cases.md"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-03-09T12:00:00Z",
                "cases": [
                    {
                        "name": "opensees_example_ex50_frame2d_analyze_static_cycle",
                        "size": "medium",
                        "opensees": {"median_s": 3.0},
                        "openseesmp": {"median_s": 2.25},
                        "strut": {"median_s": 1.5},
                    },
                    {
                        "name": "opensees_example_ex50_frame2d_analyze_static_push",
                        "size": "medium",
                        "opensees": {"median_s": 3.5},
                        "openseesmp": {"median_s": 2.75},
                        "strut": {"median_s": 2.0},
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    plot_benchmarks.write_opensees_examples_markdown(
        results_path=summary_path,
        output_path=output_path,
        include_mp=True,
    )

    text = output_path.read_text(encoding="utf-8")
    assert 'bar "opensees" [3.500, 0, 0, 0, 3.000, 0, 0]' in text
    assert 'bar "openseesmp" [0, 2.750, 0, 0, 0, 2.250, 0]' in text
    assert 'bar "strut" [0, 0, 2.000, 0, 0, 0, 1.500]' in text
    assert "| # | Case | opensees | openseesmp | strut | Strut is |" in text
    assert (
        "| 2 | `ex50_frame2d_analyze_static_cycle` | 3.00 s | 2.25 s | 1.50 s | 2.0x faster |"
        in text
    )


def test_write_plots_pdf_warns_when_summary_is_missing_openseesmp(
    tmp_path: Path, capsys
):
    results_path = tmp_path / "summary.json"
    archive_dir = tmp_path / "archive"
    output_path = tmp_path / "plots.pdf"
    results_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-03-09T12:00:00Z",
                "cases": [
                    {
                        "name": "simple_case",
                        "size": "small",
                        "opensees": {"median_s": 0.012},
                        "strut": {"median_s": 0.008},
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = plot_pdf_benchmarks.write_plots_pdf(
        results_path=results_path,
        archive_dir=archive_dir,
        output_path=output_path,
        group_by="none",
    )

    captured = capsys.readouterr()
    assert result == output_path
    assert output_path.exists()
    assert (
        f"warning: no openseesmp wall timings in {results_path}; "
        "summary.json is missing those engine results"
    ) in captured.out


@pytest.mark.parametrize("use_large_results", [False, True])
def test_published_markdown_rejects_compute_only(tmp_path, use_large_results):
    wall = tmp_path / "wall.json"
    compute = tmp_path / "compute.json"
    output = tmp_path / "report.md"
    wall.write_text('{"mode": "wall_time"}')
    compute.write_text('{"mode": "compute_only"}')
    with pytest.raises(SystemExit, match="published benchmark page uses wall time"):
        plot_benchmarks.write_opensees_examples_markdown(
            results_path=wall if use_large_results else compute,
            large_results_paths=(compute,) if use_large_results else (),
            output_path=output,
        )
    assert not output.exists()


def test_compute_only_pdf_plots_analysis_time_and_filters_archive(
    tmp_path, monkeypatch
):
    compute = {
        "mode": "compute_only",
        "cases": [{"name": "sample", "strut": {"median_s": 2, "analysis_us": 10}}],
    }
    archive = tmp_path / "archive"
    archive.mkdir()
    results = tmp_path / "summary.json"
    results.write_text(json.dumps(compute))
    (archive / "compute-summary.json").write_text(json.dumps(compute))
    (archive / "wall-summary.json").write_text(
        json.dumps({**compute, "mode": "wall_time"})
    )
    plot = plot_pdf_benchmarks.plot_recent_bar
    plotted_labels = []

    def capture_bar(*args, **kwargs):
        fig = plot(*args, **kwargs)
        plotted_labels.append(fig.axes[0].get_ylabel())
        assert fig.axes[0].patches[0].get_height() == 10
        return fig

    monkeypatch.setattr(plot_pdf_benchmarks, "plot_recent_bar", capture_bar)
    output = plot_pdf_benchmarks.write_plots_pdf(
        results_path=results, archive_dir=archive, output_path=tmp_path / "plots.pdf"
    )
    timestamps, means, _ = plot_pdf_benchmarks.collect_archive_trend(
        archive, "small", 1000, 1_000_000, mode="compute_only"
    )
    assert len(timestamps) == 1
    assert means["strut"] == [10 / 1e6]
    assert plotted_labels == ["Analysis time (us)"]
    assert output.is_file()


def test_write_opensees_examples_markdown_adds_single_thread_bar_when_measured(
    tmp_path: Path,
):
    summary_path = tmp_path / "summary.json"
    output_path = tmp_path / "benchmarks.md"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-03-09T12:00:00Z",
                "metadata": {
                    "platform": {"cpu_model": "Test CPU", "physical_cores": 8},
                    "runner": {
                        "repeat": 3,
                        "strut_threads": "performance cores",
                        "strut_single_thread_pass": True,
                        "opensees_thread_env": {
                            "OPENBLAS_NUM_THREADS": "1",
                            "OMP_NUM_THREADS": "1",
                        },
                    },
                    "build": {"opensees_version": "3.7.1"},
                },
                "cases": [
                    {
                        "name": "opensees_example_ex50_frame2d_analyze_static_cycle",
                        "opensees": {"median_s": 3.0},
                        "strut_single_thread": {"median_s": 2.0},
                        "strut": {"median_s": 1.5},
                    },
                    {
                        "name": "opensees_example_ex50_frame2d_analyze_static_push",
                        "opensees": {"median_s": 3.5},
                        "strut_single_thread": {"median_s": 2.5},
                        "strut": {"median_s": 2.0},
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    plot_benchmarks.write_opensees_examples_markdown(
        results_path=summary_path,
        output_path=output_path,
    )

    text = output_path.read_text(encoding="utf-8")
    assert "Measured 2026-03-09 on Test CPU (8 cores), OpenSees 3.7.1." in text
    assert (
        "OpenSees ran the validation suite with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`."
        in text
    )
    assert "Median of 3 runs per engine." in text
    assert (
        "`opensees` is OpenSees, `strut` is Strut on one thread, and "
        "`strut-8` is Strut on 8 threads."
    ) in text
    assert 'bar "opensees" [3.500, 0, 0, 0, 3.000, 0, 0]' in text
    assert 'bar "strut" [0, 2.500, 0, 0, 0, 2.000, 0]' in text
    assert 'bar "strut-8" [0, 0, 2.000, 0, 0, 0, 1.500]' in text
    assert "| # | Case | opensees | strut | strut-8 | Strut is |" in text
    assert (
        "| 2 | `ex50_frame2d_analyze_static_cycle` | 3.00 s | 2.00 s | 1.50 s | 2.0x faster |"
        in text
    )


def test_write_opensees_examples_markdown_charts_each_large_model(tmp_path: Path):
    summary_path = tmp_path / "summary.json"
    large_path = tmp_path / "large.json"
    output_path = tmp_path / "benchmarks.md"
    summary_path.write_text(json.dumps({"cases": []}) + "\n", encoding="utf-8")
    large_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "runner": {
                        "repeat": 1,
                        "strut_threads": "4",
                        "strut_single_thread_pass": True,
                    }
                },
                "cases": [
                    {
                        "name": "tower",
                        "dofs": 155130,
                        "opensees": {"median_s": 100.0},
                        "strut_single_thread": {"median_s": 20.0},
                        "strut": {"median_s": 10.0},
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    plot_benchmarks.write_opensees_examples_markdown(
        results_path=summary_path,
        output_path=output_path,
        large_results_paths=(large_path,),
        note="The machine was not idle.",
    )

    text = output_path.read_text(encoding="utf-8")
    assert "\nThe machine was not idle.\n\n| Model | Free DOFs |" in text
    assert "| Model | Free DOFs | opensees | strut | strut-4 |" in text
    assert (
        "| `tower` | 155,130 | 100.0 s | 20.0 s (**5.0x faster**) | 10.0 s (**10.0x faster**) |"
        in text
    )
    assert "`strut-4` is Strut on 4 threads." in text
    assert "## Large models" in text
    assert "### `tower`" in text
    assert "155,130 free DOFs. One run per engine." in text
    assert (
        'x-axis ["opensees", "strut (5.0x faster)", "strut-4 (10.0x faster)"]' in text
    )
    # One bar per engine, unnamed so no legend is drawn, then the mask.
    assert (
        "    bar [100.000, 0, 0]\n    bar [0, 20.000, 0]\n    bar [0, 0, 10.000]\n    bar [0, 0, 0]"
        in text
    )


def test_markdown_lists_all_families_and_absolute_wall_time_losses(
    tmp_path, monkeypatch
):
    # These fixtures time in milliseconds; keep them above the cutoff.
    monkeypatch.setattr(plot_benchmarks, "MIN_PUBLISHED_SECONDS", 0.010)
    cases = [
        {
            "name": "gallery_slow",
            "opensees": {"median_s": 0.06},
            "strut": {"median_s": 0.09},
        },
        {
            "name": "opensees_source_example_99",
            "opensees": {"median_s": 0.01},
            "strut": {"median_s": 0.031},
        },
        {
            "name": "opensees_example_soil",
            "tcl_source": "OpenSeesExamplesPractical/soil.tcl",
            "opensees": {"median_s": 0.051},
            "strut": {"median_s": 0.052},
        },
        {"name": "strut_incomplete", "strut": {"median_s": 0.01}},
        {"name": "strut_untimed"},
        {
            "name": "strut_tiny",
            "opensees": {"median_s": 0.009},
            "strut": {"median_s": 0.0099},
        },
    ]
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"cases": cases}))
    output = tmp_path / "output.md"
    plot_benchmarks.write_opensees_examples_markdown(
        results_path=path,
        output_path=output,
    )
    text = output.read_text()
    assert "### Practical and geotechnical examples" in text
    assert "### OpenSees source examples and verification" in text
    assert "### STAIRlab gallery" in text
    assert "### Strut validation cases" in text
    assert "strut_incomplete" in text
    assert "strut_tiny" not in text
    assert "strut_untimed" in text
    assert "1 more case ran under 10 ms on every engine" in text
    loss_section = text.split("## Cases where Strut takes longer")[1]
    assert loss_section.index("gallery_slow") < loss_section.index(
        "opensees_source_example_99"
    )
    assert "| `opensees_example_soil` | 51.0 ms | 52.0 ms | 1.00 ms |" in loss_section


def test_markdown_counts_fast_wall_cases_even_with_longer_analysis_metrics(tmp_path):
    tiny = {
        "opensees": {"median_s": 0.002, "analysis_us": 2_000_000},
        "strut": {"median_s": 0.003, "analysis_us": 3_000_000},
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"cases": [{"name": "tiny_a", **tiny}]}))
    output = tmp_path / "output.md"
    plot_benchmarks.write_opensees_examples_markdown(
        results_path=path, output_path=output
    )
    text = output.read_text()
    assert "## Wall time" in text
    assert "1 more case ran under 1 s on every engine" in text
    assert "tiny_a" not in text
    assert "## End-to-end time" not in text
    assert "analysis and recorder output" in text


def test_markdown_preserves_large_models_and_updates_the_wall_time_total(tmp_path):
    path = tmp_path / "summary.json"
    large = tmp_path / "large.json"
    output = tmp_path / "output.md"

    def write_examples(seconds):
        path.write_text(
            json.dumps(
                {
                    "mode": "wall_time",
                    "cases": [
                        {
                            "name": "example",
                            "opensees": {"median_s": seconds, "analysis_us": 20},
                            "strut": {"median_s": 1.25, "analysis_us": 10},
                        },
                    ],
                }
            )
        )

    write_examples(2)
    large.write_text(
        json.dumps(
            {
                "mode": "wall_time",
                "cases": [
                    {
                        "name": "tower",
                        "opensees": {"median_s": 50},
                        "strut": {"median_s": 10},
                    },
                ],
            }
        )
    )
    plot_benchmarks.write_opensees_examples_markdown(
        results_path=path, output_path=output, large_results_paths=(large,)
    )
    _, previous = output.read_text().split("## Large models\n", 1)
    write_examples(5)
    plot_benchmarks.write_opensees_examples_markdown(
        results_path=path, output_path=output, preserve_large_models=True
    )
    text = output.read_text()
    headline, following = text.split("## Large models\n", 1)
    assert headline.count("| Model |") == 1
    assert "| `tower` |  | 50.0 s | 10.0 s (**5.0x faster**) |" in headline
    assert (
        "| Validation suite, 1 comparable cases |  | 5.00 s | 1.25 s (**4.0x faster**) |"
        in headline
    )
    assert previous.split("## Wall time")[0] == following.split("## Wall time")[0]


@pytest.mark.parametrize("total_steps", [40, 410])
def test_refresh_large_results_keeps_megatall_python_subsection(
    tmp_path: Path, total_steps
):
    tower = f"megatall_model1_{total_steps}steps"
    summary = tmp_path / "summary.json"
    large = tmp_path / "large.json"
    output = tmp_path / "benchmarks.md"
    summary.write_text(json.dumps({"cases": []}), encoding="utf-8")
    large.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "name": tower,
                        "opensees": {"median_s": 100},
                        "strut": {"median_s": 10},
                    },
                    {
                        "name": "other",
                        "opensees": {"median_s": 50},
                        "strut": {"median_s": 5},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    python_subsection = (
        "#### Solver JSON as Python\n\n"
        "| Engine | Wall time |\n| --- | ---: |\n| Strut Python | 40 s |\n\n"
        "[Reproduction commands](../benchmark/README.md)\n\n"
    )
    output.write_text(
        "# Previous report\n\n"
        "## Large models\n\n"
        "### `megatall_model1_40steps`\n\n"
        "Stale timings\n\n"
        f"{python_subsection}"
        "#### Another subsection\n\n"
        "Stale subsection\n\n"
        "### `other`\n\n"
        "#### Solver JSON as Python\n\n"
        "An unrelated subsection\n\n",
        encoding="utf-8",
    )

    if total_steps == 410:
        python_subsection = python_subsection.replace(
            "#### Solver JSON as Python\n\n",
            "#### Solver JSON as Python\n\nThis historical comparison used 10 gravity and 30 earthquake steps.\n\n",
        )
    for _ in range(2):
        plot_benchmarks.write_opensees_examples_markdown(
            results_path=summary, output_path=output, large_results_paths=(large,)
        )
        text = output.read_text(encoding="utf-8")
        assert "Stale" not in text
        assert "An unrelated subsection" not in text
        assert text.count(python_subsection) == 1
        assert f"{python_subsection}### `other`" in text
        assert f"| `{tower}` |  | 100.0 s | 10.0 s" in text


def test_pair_megatall_wall_times():
    tower = {
        "name": "megatall_model1_40steps",
        "dofs": 162624,
        "strut": {"median_s": 9.2},
    }
    reference = {
        "name": tower["name"] + "_umfpack",
        "dofs": 162624,
        "opensees": {"median_s": 1094},
    }
    large = [{"cases": [tower], "repeat": 3}]
    umfpack = {"cases": [reference], "mode": "wall_time", "repeat": 3}
    plot_benchmarks.pair_megatall_results(large, umfpack)
    assert tower["opensees"] == reference["opensees"]
    assert "OpenSees used UmfPack and Strut used SparseSYM" in tower["notes"]
    tower["group_tcl_recorders"] = True
    with pytest.raises(ValueError, match="matching MegaTall"):
        plot_benchmarks.pair_megatall_results(large, umfpack)
    reference["group_tcl_recorders"] = True
    plot_benchmarks.pair_megatall_results(large, umfpack)
    assert "grouped Tcl recorders" in tower["notes"]
    reference["dofs"] = 42
    with pytest.raises(ValueError, match="matching MegaTall"):
        plot_benchmarks.pair_megatall_results(large, umfpack)


def test_hybrid_wall_time_is_only_shown_for_measured_models():
    tower = {
        "name": "megatall_model1_40steps",
        "opensees": {"median_s": 100},
        "strut_single_thread": {"median_s": 25},
        "strut": {"median_s": 10},
        "strut_hybrid": {"median_s": 8},
    }
    frame = {"name": "frame", "strut": {"median_s": 2}}
    summary = {
        "metadata": {"runner": {"strut_threads": "8"}},
        "cases": [tower, frame],
    }
    table = plot_benchmarks._summary_lines({}, [summary], include_mp=False)
    assert "Strut Hybrid (8 cores + GPU, experimental)" in table[0]
    assert "8.00 s (**12.5x faster**)" in table[2]
    assert table[3].endswith(" — |")
    plots = "\n".join(plot_benchmarks._large_model_lines(summary, []))
    assert plots.count("Strut Hybrid (8 cores + GPU, experimental)") == 1
    assert "bar [0, 0, 0, 8.000]" in plots


def test_megatall_speedups_use_matching_core_counts():
    times = {
        "opensees": 240.0,
        "strut_single_thread": 30.0,
        "opensees_8_cores": 160.0,
        "strut": 10.0,
        "strut_hybrid": 8.0,
    }
    keys = list(times)
    cells = plot_benchmarks._time_cells(times, keys, ratios=True)
    assert "8.0x faster" in cells[1]
    assert "16.0x faster" in cells[3]
    assert "20.0x faster" in cells[4]

    del times["opensees_8_cores"]
    cells = plot_benchmarks._time_cells(times, keys, ratios=True)
    assert cells[2] == "—"
    assert "faster" not in cells[3]


def test_matched_megatall_chart_checks_threads_and_hybrid_samples(tmp_path):
    module = plot_benchmarks
    tower = {
        "mode": "wall_time",
        "repeat": 3,
        "metadata": {"runner": {"strut_threads": "8"}},
        "cases": [
            {
                "name": module.MEGATALL_CASE,
                "dofs": 162624,
                "group_tcl_recorders": True,
                "strut_single_thread": {"median_s": 30},
                "strut": {"median_s": 10},
            }
        ],
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(tower))
    hybrid = tmp_path / "hybrid-times.json"
    for invalid in ([8, 9], [8, 9, -1], [8, 9, float("nan")]):
        hybrid.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="Hybrid wall time"):
            module.load_large_summaries([path], hybrid)
    hybrid.write_text("[9,7,8]")
    large = module.load_large_summaries([path], hybrid)

    def opensees(threads, seconds):
        return {
            "mode": "wall_time",
            "repeat": 3,
            "metadata": {
                "runner": {
                    "opensees_thread_env": {
                        "OMP_NUM_THREADS": threads,
                        "OPENBLAS_NUM_THREADS": threads,
                    }
                }
            },
            "cases": [
                {
                    "name": module.MEGATALL_CASE + "_umfpack",
                    "dofs": 162624,
                    "group_tcl_recorders": True,
                    "opensees": {"median_s": seconds},
                }
            ],
        }

    one, eight = opensees("1", 240), opensees("8", 160)
    with pytest.raises(ValueError, match="8 threads"):
        module.pair_megatall_results(large, one, one)
    module.pair_megatall_results(large, one, eight)
    table = module._summary_lines({}, large, include_mp=False)
    assert (
        "8.0x faster" in table[2]
        and "16.0x faster" in table[2]
        and "20.0x faster" in table[2]
    )
    assert "bar [0, 0, 0, 0, 8.000]" in "\n".join(
        module._large_model_lines(large[0], [])
    )
    assert json.loads(path.read_text()) == tower


@pytest.mark.parametrize(
    ("serial_seconds", "headline", "one_core"),
    [(171.2, 10, "8.6×"), (240.0, 12, "12.0×")],
)
@pytest.mark.parametrize("earthquake_steps", [30, 400])
def test_readme_sp_baseline_applies_only_to_megatall(
    tmp_path, serial_seconds, headline, one_core, earthquake_steps
):
    import runpy

    readme_plot = runpy.run_path(
        str(REPO_ROOT / "scripts/docs/plot_readme_benchmark.py")
    )
    tower = f"megatall_model1_{earthquake_steps + 10}steps"
    tower_repeat = 1 if earthquake_steps == 400 else 3
    run_metadata = {
        "mode": "wall_time",
        "git_rev": "abcdef1",
        "repeat": 3,
        "generated_at": "2026-12-17T12:00:00Z",
        "metadata": {"runner": {"strut_threads": "8", "repeat": 3}},
    }

    def summary(file, cases, metadata=run_metadata):
        path = tmp_path / file
        path.write_text(json.dumps({**metadata, "cases": cases}))
        return path

    timings = {
        "dofs": 100,
        "group_tcl_recorders": True,
        "opensees": {"median_s": 230},
        "strut": {"median_s": 10},
        "strut_single_thread": {"median_s": 20},
    }
    large = summary(
        "large.json",
        [dict(timings, name=tower)],
        {
            **run_metadata,
            "repeat": tower_repeat,
            "metadata": {"runner": {"strut_threads": "8", "repeat": tower_repeat}},
        },
    )
    frames = summary(
        "frames.json",
        [
            dict(timings, name="rc_frame3d_force_5x5x8", opensees={"median_s": 150}),
            dict(
                timings,
                name="rc_frame3d_disp_pdelta_5x5x8",
                dofs=1728,
                opensees={"median_s": 197.4},
            ),
        ],
    )
    validation = summary("validation.json", [dict(timings, name="validation")])
    serial = summary(
        "umfpack.json",
        [
            {
                "name": tower + "_umfpack",
                "dofs": 100,
                "group_tcl_recorders": True,
                "opensees": {"median_s": serial_seconds},
            }
        ],
        {
            **run_metadata,
            "repeat": tower_repeat,
            "metadata": {
                "runner": {
                    "opensees_thread_env": {
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                    }
                }
            },
        },
    )
    sp_path = tmp_path / "sp.json"
    sp = {
        "ranks": 8,
        "matches_reference": True,
        "times_s": [35] if tower_repeat == 1 else [36, 35, 34],
        "response_rows": earthquake_steps + 10,
    }
    sp_path.write_text(json.dumps(sp))
    readme = tmp_path / "README.md"
    readme.write_text(
        "<!-- readme-benchmark-intro:start -->\n"
        "<!-- readme-benchmark-intro:end -->\n"
        "<!-- readme-benchmark-performance:start -->\n"
        "<!-- readme-benchmark-performance:end -->\n"
    )

    _, values = readme_plot["_update_readme"](
        readme, validation, [large, frames], serial, sp_path=sp_path
    )
    assert ("OpenSeesSP (8 cores, patched)", 35.0, "") in values
    assert ("Strut (8 cores)", 10.0, "3.5x faster") in values
    assert ("Strut (1 core)", 20.0, one_core.replace("×", "x") + " faster") in values
    text = readme.read_text()
    assert text.count("(**3.5x**)") == 1
    intro = text.split("<!-- readme-benchmark-intro:start -->", 1)[1].split(
        "<!-- readme-benchmark-intro:end -->", 1
    )[0]
    assert f"**Up to {headline}× faster than OpenSees on one core.**" in intro
    if headline == 10:
        assert "9.9×" in intro
        assert "1,728" in intro
        assert "displacement-based" in intro
        assert "P-Delta" in intro
    workload = (
        " over 10 gravity and 400 earthquake steps" if earthquake_steps == 400 else ""
    )
    assert (
        f"On the [MegaTall benchmark](#performance){workload}, "
        f"Strut was {one_core} faster than OpenSees on one core "
        "and 3.5× faster than patched OpenSeesSP on eight cores."
    ) in intro
    assert "patched OpenSeesSP 3.8.0" in text
    assert "eight MPI ranks" in text
    assert "#openseessp-on-megatall" in text
    if earthquake_steps == 400:
        assert "Mega-tall building, 100 DOFs, 400 earthquake steps" in text
        assert (
            "wall time with recorders for 10 gravity and 400 earthquake steps" in text
        )
        assert "0.6 seconds" not in text
        assert "MegaTall used wall time from one run" in text
        assert "frame benchmarks used median wall time over 3 runs" in text
        assert "validation suite used median wall time over 3 runs" in text
        sp_path.write_text(json.dumps({**sp, "response_rows": 40}))
        with pytest.raises(ValueError, match="same MegaTall step count"):
            readme_plot["_update_readme"](
                readme, validation, [large, frames], serial, sp_path=sp_path
            )
    readme.write_text(
        text.replace(
            "OpenSeesSP (8 cores, patched)", "OpenSeesSP (patched + optimized)"
        )
    )
    assert readme_plot["read_headline"](readme)[1] == values

    sp_path.write_text(
        json.dumps({"ranks": 8, "matches_reference": False, "times_s": [36, 35, 34]})
    )
    with pytest.raises(ValueError, match="matches the reference"):
        readme_plot["_update_readme"](
            readme, validation, [large, frames], serial, sp_path=sp_path
        )


def test_readme_chart_uses_table_workload(tmp_path):
    import runpy

    readme_plot = runpy.run_path(
        str(REPO_ROOT / "scripts/docs/plot_readme_benchmark.py")
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        "| Model | OpenSees (1 core) | Strut (1 core) | OpenSeesSP (8 cores, patched) | Strut (8 cores) | Strut Hybrid |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Mega-tall building, 162,624 DOFs, 400 earthquake steps | 2928.93 s | 358.39 s | 418.97 s | 108.98 s | 99.77 s |\n"
    )
    title, times = readme_plot["read_headline"](readme)
    output = tmp_path / "chart.svg"
    readme_plot["draw"](title, times, readme_plot["THEMES"]["light"], output)
    svg = output.read_text()
    assert "<!-- Mega-tall building, 162,624 DOFs -->" in svg
    assert "Wall time with recorders for 10 gravity + 400 earthquake steps." in svg
    assert [seconds for _, seconds, _ in times] == [
        2928.93,
        358.39,
        418.97,
        108.98,
        99.77,
    ]


def test_sp_summary_recovers_legacy_response_rows(tmp_path):
    path = tmp_path / "sp.json"
    path.write_text(
        json.dumps(
            {
                "ranks": 8,
                "matches_reference": True,
                "times_s": [418.97],
                "trials": [{"comparison": {"reaction.txt": {"responses": 410 * 116}}}],
            }
        )
    )
    assert plot_benchmarks.load_sp_summary(path)["total_steps"] == 410
