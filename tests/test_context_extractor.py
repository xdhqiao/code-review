from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from context_extractor import extract_context_from_2_versions_file


ROOT = Path(__file__).resolve().parents[1]


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")


def find_callee(result: dict, short_name: str) -> dict:
    for context in result["change_contexts"]:
        for callee in context["callee_definitions"]:
            if callee["short_name"] == short_name:
                return callee
    raise AssertionError(f"callee {short_name!r} not found")


class ContextExtractorTests(unittest.TestCase):
    def test_c_include_resolves_cross_file_definitions_and_declarations(self) -> None:
        result = extract_context_from_2_versions_file(
            ROOT / "examples" / "master" / "main.c",
            ROOT / "examples" / "wip_branch_a" / "main.c",
            prefer_tree_sitter=False,
        )

        self.assertEqual(result["language"], "c")
        self.assertTrue(result["diff"]["hunks"][0]["added_new_lines"])
        self.assertTrue(result["change_analysis"]["context_completeness"]["has_changed_symbols"])

        load_balance = find_callee(result, "load_balance")
        self.assertIsNotNone(load_balance["current_definition"])
        self.assertTrue(load_balance["current_definition"]["file"].endswith("account.c"))
        self.assertTrue(load_balance["project_declarations"])
        self.assertTrue(load_balance["project_declarations"][0]["file"].endswith("account.h"))

    def test_python_import_resolves_class_method_and_owner_definition(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for version in ("master", "current"):
                write_file(
                    root / version / "services" / "user.py",
                    """
                    class UserService:
                        def active(self, user_id):
                            return user_id > 0

                        def score(self, user_id):
                            return 10
                    """,
                )

            write_file(
                root / "master" / "app.py",
                """
                from services.user import UserService

                def handle(user_id):
                    service = UserService()
                    if not service.active(user_id):
                        return 0
                    return service.score(user_id)
                """,
            )
            write_file(
                root / "current" / "app.py",
                """
                from services.user import UserService

                def handle(user_id):
                    service = UserService()
                    if service.score(user_id) <= 0:
                        return 0
                    return service.score(user_id)
                """,
            )

            result = extract_context_from_2_versions_file(
                root / "master" / "app.py",
                root / "current" / "app.py",
                prefer_tree_sitter=False,
            )

        self.assertEqual(result["language"], "python")
        self.assertIn("handle", {item["short_name"] for item in result["change_analysis"]["changed_symbols"]})
        score = find_callee(result, "score")
        self.assertIsNotNone(score["current_definition"])
        self.assertTrue(score["current_definition"]["file"].endswith("user.py"))
        self.assertEqual(score["current_owner_definition"]["short_name"], "UserService")

    def test_cpp_method_resolves_out_of_line_definition_and_owner_class(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for version, operator in (("master", "<"), ("current", "<=")):
                write_file(
                    root / version / "account.hpp",
                    """
                    #pragma once

                    class Account {
                    public:
                        int balance(int user_id) const;
                    };
                    """,
                )
                write_file(
                    root / version / "account.cpp",
                    """
                    #include "account.hpp"

                    int Account::balance(int user_id) const {
                        return 100;
                    }
                    """,
                )
                write_file(
                    root / version / "main.cpp",
                    f"""
                    #include "account.hpp"

                    int transfer(Account& account, int user_id, int amount) {{
                        if (account.balance(user_id) {operator} amount) {{
                            return -1;
                        }}
                        return 0;
                    }}
                    """,
                )

            result = extract_context_from_2_versions_file(
                root / "master" / "main.cpp",
                root / "current" / "main.cpp",
                prefer_tree_sitter=False,
            )

        self.assertEqual(result["language"], "cpp")
        balance = find_callee(result, "balance")
        self.assertIsNotNone(balance["current_definition"])
        self.assertTrue(balance["current_definition"]["file"].endswith("account.cpp"))
        self.assertEqual(balance["current_owner_definition"]["short_name"], "Account")
        self.assertTrue(balance["current_owner_definition"]["file"].endswith("account.hpp"))


if __name__ == "__main__":
    unittest.main()
