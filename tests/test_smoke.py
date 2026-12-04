"""Phase 1 smoke tests and Zero-AI compliance guard for phase-video-vibrometry."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import phase_video_vibrometry
from phase_video_vibrometry.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

FORBIDDEN_AI_PACKAGES = frozenset(
    {
        "torch",
        "torchvision",
        "torchaudio",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "onnx",
        "onnxruntime",
        "sklearn",
        "scikit-learn",
        "scikit_learn",
        "lightgbm",
        "xgboost",
        "ultralytics",
        "transformers",
        "mediapipe",
        "timm",
        "albumentations",
    }
)


def _normalize_dist_name(requirement: str) -> str:
    """Extract and normalize the distribution name from a PEP 508 requirement."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    if not match:
        return requirement.strip().lower()
    return match.group(1).lower().replace("_", "-")


def _extract_attr_chain(node: ast.AST) -> list[str]:
    """Return dotted attribute chain for an AST Attribute/Name expression."""
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    parts.reverse()
    return parts


def test_package_import_and_version() -> None:
    """Verify the package imports cleanly and exposes version 0.1.0."""
    assert phase_video_vibrometry.__version__ == "0.1.0"


def test_cli_version_and_help(capsys) -> None:
    """Verify CLI --version via main() and --help via subprocess exit with code 0."""
    exit_code = main(["--version"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "0.1.0" in captured.out

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(SRC_DIR)
    )

    help_proc = subprocess.run(
        [sys.executable, "-m", "phase_video_vibrometry.cli", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "phase-video-vibrometry" in help_proc.stdout
    assert "generate-synthetic" in help_proc.stdout
    assert "analyze" in help_proc.stdout
    assert "evaluate" in help_proc.stdout


def test_zero_ai_dependencies_and_imports() -> None:
    """Enforce the 0% AI/ML/DL constraint across pyproject.toml and all src/ ASTs."""
    pyproject_data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = pyproject_data.get("project", {})

    all_requirements: list[str] = list(project.get("dependencies", []))
    for group_reqs in project.get("optional-dependencies", {}).values():
        all_requirements.extend(group_reqs)
    for req in pyproject_data.get("build-system", {}).get("requires", []):
        if isinstance(req, str):
            all_requirements.append(req)
    for group_items in pyproject_data.get("dependency-groups", {}).values():
        if isinstance(group_items, list):
            for item in group_items:
                if isinstance(item, str):
                    all_requirements.append(item)

    forbidden_normalized = {name.replace("_", "-") for name in FORBIDDEN_AI_PACKAGES}
    dep_violations: list[str] = []
    for req in all_requirements:
        dist_name = _normalize_dist_name(req)
        if dist_name in forbidden_normalized:
            dep_violations.append(f"pyproject.toml dependency '{req}'")

    assert not dep_violations, f"Forbidden AI/ML dependencies found: {dep_violations}"

    py_files = sorted(SRC_DIR.rglob("*.py"))
    if SCRIPTS_DIR.exists():
        py_files.extend(sorted(SCRIPTS_DIR.rglob("*.py")))
    assert py_files, f"Expected Python source files under {SRC_DIR}"

    forbidden_cv2_submodules = frozenset({"dnn", "ml"})
    ast_violations: list[str] = []
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        rel_path = py_file.relative_to(REPO_ROOT)

        # Pass 1: collect all local aliases of cv2 before inspecting attributes/getattr.
        cv2_aliases: set[str] = {"cv2"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "cv2" and alias.asname:
                        cv2_aliases.add(alias.asname)

        # Pass 2: validate imports, attribute accesses, and dynamic imports.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    lower_name = alias.name.lower()
                    root_mod = lower_name.split(".")[0]
                    if root_mod in FORBIDDEN_AI_PACKAGES:
                        ast_violations.append(
                            f"{rel_path}:{node.lineno}: forbidden import '{alias.name}'"
                        )
                    for sub in forbidden_cv2_submodules:
                        if lower_name == f"cv2.{sub}" or lower_name.startswith(f"cv2.{sub}."):
                            ast_violations.append(
                                f"{rel_path}:{node.lineno}: forbidden import '{alias.name}'"
                            )

            elif isinstance(node, ast.ImportFrom):
                module_name = (node.module or "").lower()
                root_mod = module_name.split(".")[0] if module_name else ""
                if root_mod in FORBIDDEN_AI_PACKAGES:
                    ast_violations.append(
                        f"{rel_path}:{node.lineno}: forbidden import from '{node.module}'"
                    )
                for sub in forbidden_cv2_submodules:
                    if module_name == f"cv2.{sub}" or module_name.startswith(f"cv2.{sub}."):
                        ast_violations.append(
                            f"{rel_path}:{node.lineno}: forbidden import from '{node.module}'"
                        )
                if module_name == "cv2":
                    for alias in node.names:
                        if alias.name.lower() in forbidden_cv2_submodules:
                            ast_violations.append(
                                f"{rel_path}:{node.lineno}: forbidden 'from cv2 import {alias.name}'"
                            )

            elif isinstance(node, ast.Attribute):
                chain = _extract_attr_chain(node)
                if len(chain) >= 2 and chain[0] in cv2_aliases and chain[1].lower() in forbidden_cv2_submodules:
                    ast_violations.append(
                        f"{rel_path}:{node.lineno}: forbidden attribute access '{'.'.join(chain)}'"
                    )

            elif isinstance(node, ast.Call):
                func_chain = _extract_attr_chain(node.func)
                if func_chain in (["importlib", "import_module"], ["import_module"], ["__import__"]):
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        target = node.args[0].value.lower()
                        target_root = target.split(".")[0]
                        is_forbidden_cv2 = any(
                            target == f"cv2.{sub}" or target.startswith(f"cv2.{sub}.")
                            for sub in forbidden_cv2_submodules
                        )
                        if target_root in FORBIDDEN_AI_PACKAGES or is_forbidden_cv2:
                            ast_violations.append(
                                f"{rel_path}:{node.lineno}: forbidden dynamic import '{target}'"
                            )
                if func_chain == ["getattr"] and len(node.args) >= 2:
                    obj_chain = _extract_attr_chain(node.args[0])
                    if (
                        obj_chain
                        and obj_chain[0] in cv2_aliases
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                        and node.args[1].value.lower() in forbidden_cv2_submodules
                    ):
                        ast_violations.append(
                            f"{rel_path}:{node.lineno}: forbidden getattr(cv2, '{node.args[1].value}')"
                        )

    assert not ast_violations, f"Forbidden AI/ML imports or cv2.dnn/cv2.ml usage found: {ast_violations}"
