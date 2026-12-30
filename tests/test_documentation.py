"""Guard relative Markdown links and documented benchmark module paths."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("benchmarks", "configs", "docs", "experiments", "research")
PAGES = {ROOT / "README.md"} | {
    page for folder in FOLDERS for page in (ROOT / folder).rglob("*.md")
}


def headings(page):
    titles = re.findall(r"^#{1,6} (.+)$", page.read_text(), re.MULTILINE)
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}


def test_local_links_and_navigation():
    links = {}
    for page in PAGES:
        links[page] = set()
        for href in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            assert target.is_relative_to(ROOT) and target.exists(), (page, href)
            if target.is_dir() and (target / "README.md").is_file():
                target /= "README.md"
            if target.suffix == ".md" and url.fragment:
                assert unquote(url.fragment) in headings(target), (page, href)
            links[page].add(target)

    reached = set()
    pending = [ROOT / "README.md"]
    while pending:
        page = pending.pop()
        if page not in reached:
            reached.add(page)
            pending.extend(links.get(page, ()))
    assert not PAGES - reached, "Link new pages from the guide or study index"


def test_documented_benchmark_modules_exist():
    for page in PAGES:
        for module in re.findall(r"(?:-m |from )(benchmarks\.[\w.]+)", page.read_text()):
            assert ROOT.joinpath(*module.split(".")).with_suffix(".py").is_file(), (page, module)


def test_architecture_diagram_appears_once():
    assert (ROOT / "docs/architecture.md").read_text().count("](architecture.svg)") == 1
