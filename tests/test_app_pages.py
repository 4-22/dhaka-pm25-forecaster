from pathlib import Path

from app.pages import parse_published_readme_summary


def test_published_baseline_and_base_rates_are_read_from_readme():
    readme = Path(__file__).parents[1] / "README.md"
    summary = parse_published_readme_summary(readme.read_text(encoding="utf-8"))
    assert summary["base_rates"]["test"] == {"gt35_5": 79.7, "gt55_5": 59.9}
    assert summary["always_positive"]["24"] == {"f1_35_5": 87.9, "f1_55_5": 73.4}
    assert summary["always_positive"]["48"] == {"f1_35_5": 87.5, "f1_55_5": 72.8}
