"""The agent skill in plugins/crossbridge: manifests, portability, and that everything the skill
names exists (crossbridge objects, their keyword arguments and methods, model names, model
parameters, gotranx schemes, `.ode` files and repository paths). Names in other packages
(zero-mech, fenicsx-pulse, simcardemsx, gotranx's own API) are not checked."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

import crossbridge
import crossbridge.utils

ROOT = Path(__file__).resolve().parents[1]
REPO = "crossbridge"
OWNER = "ComputationalPhysiology"
SKILL_NAME = "crossbridge-models"
IMPORT_NAME = "crossbridge"
FORBIDDEN_TOOL_NAMES = ("AskUserQuestion", "TodoWrite", "Skill tool", "Agent tool", "subagent_type")
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
MODELS = crossbridge.MODEL_REGISTRY
# What a name in a snippet refers to before any import: the package's own exports, so that inline
# code such as `Land2017(num_cells=1)` is checked.
SNIPPET_NAMESPACE: dict[str, Any] = {
    **{name: getattr(crossbridge, name) for name in crossbridge.__all__},
    "crossbridge": crossbridge,
}
# Parameter-set classmethods besides default_parameters(); their keys are valid params too.
EXTRA_PARAMETER_SETS = (
    "diabetic_parameters",
    "rabbit_parameters",
    "whole_organ_parameters",
    "torord_land_parameters",
)
# The oldest gotranx with every scheme the skill names (rush_larsen_2 is new in 2.10).
GOTRANX_FOR_SCHEMES = "2.10"

# `.ode` files the user generates (not in the package), named in the skill's examples.
USER_ODE_FILES = {"torord_dyn_cl.ode"}
# Parameter names the skill misspells on purpose, to show that a wrong key is ignored.
DELIBERATELY_WRONG_PARAMETERS = {"Tref_typo"}


def _marketplace() -> dict:
    return json.loads(MARKETPLACE.read_text(encoding="utf-8"))


def _plugin_dir() -> Path:
    (entry,) = _marketplace()["plugins"]
    return (ROOT / entry["source"]).resolve()


def _skill_dir() -> Path:
    return _plugin_dir() / "skills" / SKILL_NAME


def _skill_files() -> list[Path]:
    return sorted(_skill_dir().glob("*.md"))


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _skill_files())


def _python_blocks(text: str) -> list[str]:
    # Blocks inside a list item are indented in the Markdown source.
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", text, flags=re.S)]


def _inline_code(text: str) -> list[str]:
    without_blocks = re.sub(r"```.*?```", "", text, flags=re.S)
    # Inline code may wrap onto the next line in the Markdown source.
    return [" ".join(s.split()) for s in re.findall(r"`([^`]+)`", without_blocks)]


def _code_spans(text: str) -> list[str]:
    """Fenced code blocks and inline code: where the skill names API, commands and paths."""
    return re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S) + _inline_code(text)


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    block = text.split("---\n", 2)[1]
    out = {}
    for line in block.splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip()
    return out


# --- Manifests and portability ---------------------------------------------------------------


def test_marketplace_manifest():
    data = _marketplace()
    assert data["name"] == REPO
    assert data["owner"]["name"]
    (entry,) = data["plugins"]
    assert entry["name"] == REPO
    assert entry["source"] == f"./plugins/{REPO}"
    assert (_plugin_dir() / ".claude-plugin" / "plugin.json").is_file()


def test_plugin_manifest_has_no_version():
    """Without a version, plugin installs follow the repository's commits; a version would hold
    users on it until someone remembers to change it at release."""
    plugin = json.loads(
        (_plugin_dir() / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    assert plugin["name"] == REPO
    assert "version" not in plugin
    (entry,) = _marketplace()["plugins"]
    assert "version" not in entry


def test_skill_frontmatter_is_portable_and_small():
    text = (_skill_dir() / "SKILL.md").read_text(encoding="utf-8")
    meta = _frontmatter(text)
    assert set(meta) <= {"name", "description", "license", "metadata"}, set(meta)
    assert meta["name"] == SKILL_NAME
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"]) and len(meta["name"]) <= 64
    assert 0 < len(meta["description"]) <= 1024
    assert len(text.splitlines()) < 500
    assert (_skill_dir() / "gotchas.md").is_file()


def test_skill_portable_wording():
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    assert not hits, f"agent-specific tool names in the skill: {hits}"


def test_skill_relative_links_resolve():
    for path in _skill_files():
        for target in re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", path.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", target):
                continue
            assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_skill_repo_links_exist():
    """Every link to a file in this repository on GitHub points to a file that exists."""
    pattern = rf"github\.com/{OWNER}/{REPO}/(?:blob|tree)/main/([^)\s>#`]+)"
    paths = set(re.findall(pattern, _skill_text()))
    missing = sorted(p for p in paths if not (ROOT / p.rstrip("/")).exists())
    assert not missing, f"links to files that do not exist: {missing}"


def test_skill_repo_paths_exist():
    """Every backticked path into the repository (`demo/...`, `docs/...`, `tools/...`,
    `src/crossbridge/...`) and every `.ode` file named exists."""
    names = set()
    odes = set()
    for span in _code_spans(_skill_text()):
        names |= set(re.findall(r"(?<![\w/.-])((?:demo|docs|tools|tests|src)/[\w./-]*\w)", span))
        odes |= set(re.findall(r"(?<![\w/.-])(\w+\.ode)\b", span))
    assert names, "the skill should name demo scripts"
    missing = sorted(n for n in names if not (ROOT / n).exists())
    package = ROOT / "src" / IMPORT_NAME
    missing += sorted(
        f"{o} (in src/{IMPORT_NAME})" for o in odes - USER_ODE_FILES if not (package / o).exists()
    )
    assert not missing, f"paths that do not exist: {missing}"


# --- Names, signatures and choices -----------------------------------------------------------


def _resolve(dotted: str) -> Any:
    head, *rest = dotted.split(".")
    parts = [IMPORT_NAME, head, *rest] if head != IMPORT_NAME else [head, *rest]
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(dotted)


def test_skill_package_names_resolve():
    """Every dotted name the skill writes in code (`crossbridge.X`, `Land2017.ODE_FILE`,
    `utils.calcium_trace`, `CardiacActivationModel.get_active_stiffness`, ...) exists."""
    heads = "|".join(sorted(SNIPPET_NAMESPACE, key=len, reverse=True))
    pattern = rf"(?<![\w/.-])((?:{heads})(?:\.[A-Za-z_]\w*)+)"
    names = {n for span in _code_spans(_skill_text()) for n in re.findall(pattern, span)}
    assert names, f"the skill should name {IMPORT_NAME} objects"
    bad = []
    for name in sorted(names):
        try:
            _resolve(name)
        except (ImportError, AttributeError):
            bad.append(name)
    assert not bad, f"unknown {IMPORT_NAME} names: {bad}"


def test_skill_model_names_exist():
    """Every model the skill selects by name (`get_model("X")`, `MODEL_REGISTRY["X"]`) is in the
    registry, and every model class named in the skill's code is a registered model."""
    text = _skill_text()
    named = set()
    for span in _code_spans(text):
        named |= set(re.findall(r"get_model\(\s*[\"'](\w+)[\"']", span))
        named |= set(re.findall(r"MODEL_REGISTRY\[\s*[\"'](\w+)[\"']", span))
    assert named, "the skill should select a model by name"
    missing = sorted(named - set(MODELS))
    assert not missing, f"models not in MODEL_REGISTRY: {missing}"
    # Every model is meant to be offered: one added to the package and missing from the choice
    # table in models.md is a skill that has fallen behind.
    table = (_skill_dir() / "models.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| `(\w+)` \|", table, flags=re.M))
    absent = sorted(set(MODELS) - rows)
    assert not absent, f"models without a row in models.md's table: {absent}"


def _snippets() -> list[tuple[str, ast.Module]]:
    """The skill's Python: every fenced block, and every inline span that parses as Python and
    calls something."""
    out = []
    text = _skill_text()
    for block in _python_blocks(text):
        out.append((block, ast.parse(block)))  # a block that does not parse fails here
    for span in _inline_code(text):
        if "(" not in span and not span.startswith(("from ", "import ")):
            continue
        try:
            tree = ast.parse(span)
        except SyntaxError:
            continue
        if any(isinstance(n, (ast.Call, ast.ImportFrom, ast.Import)) for n in ast.walk(tree)):
            out.append((span, tree))
    return out


# Names the skill uses for a model instance without always showing where it comes from.
CONVENTIONAL_INSTANCES = {
    "model": crossbridge.CardiacActivationModel,
    "sarcomere": crossbridge.CardiacActivationModel,
}


class _Instance:
    def __init__(self, cls: type) -> None:
        self.cls = cls


def _is_model_class(obj: Any) -> bool:
    return inspect.isclass(obj) and issubclass(obj, crossbridge.CardiacActivationModel)


def _parameter_names(cls: type[crossbridge.CardiacActivationModel]) -> set[str]:
    names = set(cls.default_parameters())
    for extra in EXTRA_PARAMETER_SETS:
        try:
            names |= set(getattr(cls, extra)())
        except (AttributeError, NotImplementedError):  # e.g. Tran2010 refuses Rice2008's rabbit set
            pass
    return names


class _Checker(ast.NodeVisitor):
    """Track what names refer to (imports, `get_model("X")`, and variables assigned a class or an
    instance), and check every call to a crossbridge callable against its signature, every model
    `params` key against the model's parameters, and every attribute read from an instance."""

    def __init__(self) -> None:
        self.env: dict[str, Any] = dict(SNIPPET_NAMESPACE)
        self.env.update({k: _Instance(v) for k, v in CONVENTIONAL_INSTANCES.items()})
        self.problems: list[str] = []
        self.calls = 0
        self.dicts: dict[str, ast.Dict] = {}

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.split(".")[0] == IMPORT_NAME:
            module = importlib.import_module(node.module)
            for alias in node.names:
                try:
                    self.env[alias.asname or alias.name] = getattr(module, alias.name)
                except AttributeError:
                    self.problems.append(f"from {node.module} import {alias.name}: no such name")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == IMPORT_NAME:
                self.env[alias.asname or alias.name.split(".")[0]] = importlib.import_module(
                    alias.name.split(".")[0]
                )

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        if isinstance(node.value, ast.Dict):  # a parameter set, passed later as params=name
            for t in node.targets:
                if isinstance(t, ast.Name):
                    self.dicts[t.id] = node.value
            return
        value = self._value(node.value)
        if value is not None:
            for t in node.targets:
                if isinstance(t, ast.Name):
                    self.env[t.id] = value

    def _value(self, node: ast.AST) -> Any:
        """What an expression evaluates to, as far as the checker can tell: a class (from
        `get_model("X")` or a name), or an instance (from calling a class)."""
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, (ast.Name, ast.Attribute)) and self._lookup(func) is (
                crossbridge.get_model
            ):
                if node.args and isinstance(node.args[0], ast.Constant):
                    return MODELS.get(str(node.args[0].value))
                return crossbridge.CardiacActivationModel
            target = self._value(func) if isinstance(func, ast.Call) else self._lookup(func)
            if inspect.isclass(target):
                return _Instance(target)
            return None
        if isinstance(node, ast.Subscript) and self._lookup(node.value) is MODELS:
            key = node.slice
            if isinstance(key, ast.Constant):
                return MODELS.get(str(key.value))
            return None
        return self._lookup(node)

    def _lookup(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Call):
            return self._value(node)
        if isinstance(node, ast.Attribute):
            base = self._lookup(node.value)
            if base is None:
                return None
            cls = base.cls if isinstance(base, _Instance) else base
            module = str(getattr(cls, "__module__", None) or getattr(cls, "__name__", ""))
            if not module.startswith(IMPORT_NAME):
                return None
            try:
                return getattr(cls, node.attr)
            except AttributeError:
                self.problems.append(f"{ast.unparse(node)}: no attribute {node.attr}")
                return None
        return None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        base = self._lookup(node.value)
        if isinstance(base, _Instance) and not hasattr(base.cls, node.attr):
            if node.attr not in _instance_attributes(base.cls):
                self.problems.append(f"{ast.unparse(node)}: {base.cls.__name__} has no {node.attr}")

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        func = node.func
        target = self._value(func) if isinstance(func, ast.Call) else self._lookup(func)
        if target is None or isinstance(target, _Instance) or not callable(target):
            return
        if not getattr(target, "__module__", "").startswith(IMPORT_NAME):
            return
        self.calls += 1
        if target is crossbridge.get_model and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value not in MODELS:
                self.problems.append(f"{ast.unparse(node)}: no model {first.value!r}")
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return
        params = signature.parameters
        takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg not in params and not takes_any:
                self.problems.append(f"{ast.unparse(node)}: no keyword argument {kw.arg!r}")
            elif kw.arg == "params" and _is_model_class(target):
                self._check_params(node, target, kw.value)

    def _check_params(
        self, node: ast.Call, cls: type[crossbridge.CardiacActivationModel], value: ast.AST
    ) -> None:
        """`params={...}` keys must be the model's parameters: a misspelled key is silently
        ignored by the models."""
        literal = self.dicts.get(value.id) if isinstance(value, ast.Name) else value
        if not isinstance(literal, ast.Dict):
            return
        if cls is crossbridge.CardiacActivationModel:  # a model chosen at run time
            allowed = set().union(*(_parameter_names(m) for m in MODELS.values()))
        else:
            allowed = _parameter_names(cls)
        for key in literal.keys:
            if not isinstance(key, ast.Constant) or key.value in DELIBERATELY_WRONG_PARAMETERS:
                continue
            if key.value not in allowed:
                self.problems.append(
                    f"{ast.unparse(node)}: {cls.__name__} has no parameter {key.value!r}"
                )


def _instance_attributes(cls: type) -> set[str]:
    """Attributes a class's `__init__` (or a base class's) assigns (`self.x = ...`)."""
    names: set[str] = set()
    for klass in inspect.getmro(cls):
        if "__init__" not in vars(klass):
            continue
        try:
            source = textwrap.dedent(inspect.getsource(vars(klass)["__init__"]))
        except (TypeError, OSError):
            continue
        names |= set(re.findall(r"self\.(\w+)\s*[:=]", source))
    return names


def test_skill_python_uses_existing_api():
    """Every import, attribute, method, keyword argument, model name and model parameter the
    skill's Python uses exists."""
    problems = []
    calls = 0
    for source, tree in _snippets():
        checker = _Checker()
        checker.visit(tree)
        problems += [f"{p}  [in: {source.strip().splitlines()[0][:60]}]" for p in checker.problems]
        calls += checker.calls
    assert calls, f"the skill should show calls into {IMPORT_NAME}"
    assert not problems, "\n".join(problems)


def test_skill_parameter_names_exist():
    """Every `Model.default_parameters()["key"]` the skill writes names one of that model's
    parameters (`params={...}` keys are checked in test_skill_python_uses_existing_api)."""
    problems = []
    for span in _code_spans(_skill_text()):
        for model, key in re.findall(r"(\w+)\.default_parameters\(\)\[\"(\w+)\"\]", span):
            cls = MODELS.get(model)
            if cls is None:
                problems.append(f"{model}: not a model")
            elif key not in _parameter_names(cls):
                problems.append(f"{model} has no parameter {key!r}")
    assert not problems, problems


def _scheme_names() -> set[str]:
    pytest.importorskip("gotranx", minversion=GOTRANX_FOR_SCHEMES)
    import gotranx.schemes

    return {s.name for s in gotranx.schemes.Scheme}


def test_skill_scheme_names_exist():
    """Every gotranx scheme the skill names in code (`--scheme X`, `scheme="X"`, `Scheme.X`)
    exists in the installed gotranx."""
    names = set()
    for span in _code_spans(_skill_text()):
        names |= set(re.findall(r"--scheme[ =]([a-z_0-9]+)", span))
        names |= set(re.findall(r"scheme=\"([a-z_0-9]+)\"", span))
        names |= set(re.findall(r"Scheme\.([a-z_0-9]+)", span))
    assert names, "the skill should name gotranx schemes"
    missing = sorted(names - _scheme_names())
    assert not missing, f"unknown gotranx schemes: {missing}"
