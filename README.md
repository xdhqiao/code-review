# Semantic Diff Context Extractor

`context_extractor.py` implements:

```python
extract_context_from_2_versions_file(master_file1, current_file2)
```

It turns two versions of one source file into review-ready context for an LLM:

- structured diff hunks with `+` / `-`, old line numbers, and new line numbers;
- complete enclosing functions/classes/rules/elements for changed lines;
- local and cross-file functions/classes called by changed lines or changed enclosing functions;
- function declarations, includes/imports, and a compact `llm_context` text block.

Supported extensions:

- C: `.c`, `.h`
- C++: `.cc`, `.cpp`, `.cxx`, `.hpp`, `.hh`, `.hxx`
- Python: `.py`
- Java: `.java`
- HTML: `.html`, `.htm`
- CSS: `.css`
- JavaScript: `.js`, `.mjs`, `.cjs`, `.jsx`
- Go: `.go`

## Usage

```python
from context_extractor import extract_context_from_2_versions_file

result = extract_context_from_2_versions_file(
    "master/main.c",
    "wip_branch_a/main.c",
    project_root=".",          # optional; inferred when omitted
    max_project_files=500,     # optional project-wide fallback scan limit
    max_related_files=80,      # optional include/import priority scan limit
)

print(result["llm_context"])
```

CLI:

```bash
python context_extractor.py master/main.c wip_branch_a/main.c --llm-text
```

Example in this repo:

```bash
python context_extractor.py examples/master/main.c examples/wip_branch_a/main.c --llm-text
```

Useful production flags:

```bash
python context_extractor.py master/main.c wip_branch_a/main.c \
  --project-root . \
  --max-related-files 120 \
  --max-project-files 1000 \
  --llm-text
```

## Output Shape

Important top-level fields:

- `change_analysis`: global semantic summary, including changed symbols, risk tags, risk score, call-resolution ratios, unresolved calls, and context-completeness checks.
- `diff.hunks`: full structured diff with `old_line`, `new_line`, `tag`, `text`, and display text.
- `change_contexts[*].semantic_change`: per-hunk semantic summary, including changed symbols, risk tags, and call-resolution status.
- `change_contexts[*].current_enclosing_definitions`: complete current functions or blocks touched by added lines.
- `change_contexts[*].master_enclosing_definitions`: complete old functions or blocks touched by deleted lines.
- `change_contexts[*].callee_definitions`: same-file and cross-file definitions/declarations of functions/classes called by changed code.
- `change_contexts[*].unresolved_callees`: calls that were detected but not resolved to a definition or declaration.
- `file_level_context`: imports/includes and declarations from both versions.
- `llm_context`: preformatted text suitable for sending to a model.

Each extracted definition includes:

- `file`: source file containing the definition;
- `origin`: `same_file` or `project`;
- `range.start_line` / `range.end_line`;
- `annotated_code`: complete definition body with line numbers and change markers.

## Cross-File Lookup

The extractor now builds a per-version project index:

- first, it resolves direct dependencies from includes/imports;
- then it adds likely companion files, such as `account.h` -> `account.c` / `account.cpp`;
- finally, it performs a bounded project-wide fallback scan under the inferred version root.

Examples:

- C/C++: `#include "account.h"` resolves the header and likely implementation files.
- Python: `import service` and `from pkg.service import check` resolve `.py` modules.
- JavaScript: `import x from "./util"` and `require("./util")` resolve local JS modules.
- Java: `import com.example.UserService;` resolves `com/example/UserService.java`.
- Go: same-package `.go` files are included, plus relative imports.

If a matched callee is a method, the extractor also tries to include the owner `class`, `struct`, or `interface` definition.

## Dependencies

Required:

- Python 3.10+.

Optional, for more precise parsing of non-Python languages:

```bash
pip install -r requirements-optional.txt
```

The implementation automatically uses `tree-sitter-language-pack` when installed, and falls back to standard-library heuristics otherwise.

Pinned optional versions:

- `tree-sitter==0.25.2`
- `tree-sitter-language-pack==1.8.1`

Download locations:

- Python: <https://www.python.org/downloads/>
- tree-sitter Python binding: <https://pypi.org/project/tree-sitter/>
- tree-sitter-language-pack: <https://pypi.org/project/tree-sitter-language-pack/>

## Design Notes

The extractor is deliberately split into two layers:

1. Change parsing layer:
   - language detection;
   - exact line-level diff;
   - changed old/new line ranges;
   - symbol table for functions/classes/rules/elements;
   - declarations and imports;
   - per-hunk changed symbol summaries;
   - coarse risk tags for routing stronger review passes.

2. Semantic context layer:
   - changed line to enclosing symbol mapping;
   - complete symbol body extraction with line numbers;
   - local callee lookup by full name and short name;
   - project-level callee lookup through includes/imports and bounded source indexing;
   - owner class/struct/interface extraction for methods;
   - declaration/include/import enrichment;
   - unresolved call reporting so the caller can decide whether to expand context;
   - LLM-safe text rendering that treats code as untrusted data.

## Tests

Run:

```bash
python -m unittest tests.test_context_extractor
```

The tests cover:

- C include resolution from `main.c` to `account.h/account.c`;
- Python import resolution from a changed function to a service class and method;
- C++ out-of-line `Class::method` resolution plus owner class extraction.
