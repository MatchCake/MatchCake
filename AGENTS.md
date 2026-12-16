# Code style

## Files
- No file-level docstrings. Move any documentation into the class docstring instead.
- For files with only module-level functions, omit the module docstring entirely.

## Comments
- No separator comments between methods or functions (e.g. no `# --- Public interface ---`).
- Inline comments inside function bodies are fine when they clarify non-obvious things (e.g. tensor shape annotations).
- Use em dashes (—) sparingly in docstrings and comments. Prefer plain sentence structure over dashes.

## Naming conventions
- Variable names must be lowercase with underscores (`snake_case`). No single-letter or abbreviated names unless the meaning is unambiguous in context (e.g. `n` for number of qubits, `k` for a loop index).
- Choose descriptive names that reflect the role of the variable (e.g. `index_sets` instead of `S_list`, `n_terms` instead of `K`, `submatrix_size` instead of `m`).
- Module-level constants must be `UPPER_SNAKE_CASE`.

## Type hints and docstrings
- All public functions and methods must have full type annotations on every parameter and the return type.
- Docstrings use Sphinx style: `:param name: description`, `:return: description`, `:rtype: type`.

## Tensors and backends
- Any function that accepts a `TensorLike` argument must return the same backend and dtype as its primary input, using `convert_and_cast_like(result, reference_input)` before returning.
- Tensor functions must support arbitrary leading batch dimensions (expressed as `...` in shape comments, e.g. `(..., 2n, 2n)`).
- Hardware-specific branches (CUDA, platform-only code) that cannot run in CI must be marked `# pragma: no cover`.

## Testing
- Every new class or module-level function must have an associated test class added in the same PR/commit.
- Tests must achieve >98% code coverage for the new code. Numerical comparisons use tolerance constants from `tests/configs.py` (`ATOL_SCALAR_COMPARISON`, `ATOL_MATRIX_COMPARISON`, etc.) — never hardcode tolerance values.
- The `tests/` folder must mirror the package structure (replacing `src/matchcake/` with `tests/` and prefixing each path segment with `test_`). For example, `src/matchcake/utils/jordan_wigner.py` → `tests/test_utils/test_jordan_wigner.py`, and `src/matchcake/devices/expval_strategies/m_pfaffian/m_pfaffian_expval_strategy.py` → `tests/test_devices/test_expval_strategies/test_m_pfaffian/test_m_pfaffian_expval_strategy.py`.
- One test class per file. Each test file contains exactly one `Test*` class.
- All tests must be methods of a `Test*` class. No module-level `test_*` functions.
- Tests must be compatible with pytest-xdist parallel execution: no shared mutable state between tests, no dependency on execution order, and no hardcoded resources (ports, file paths) that would conflict across workers.
- Prefer `np.testing` and `torch.testing` assertion helpers over bare `assert` statements for numerical comparisons. Use `torch.autograd.gradcheck` when testing gradient correctness.
- A test written from a GitHub issue must have a docstring that links the issue (e.g. `https://github.com/MatchCake/MatchCake/issues/315`).

## Class method ordering
Methods within a class must appear in this order:
1. `@staticmethod`
2. `@classmethod`
3. Constructor (`__init__`)
4. Operator / dunder methods (`__call__`, `__repr__`, …)
5. Public methods
6. Protected methods (`_method`)
7. Private methods (`__method`)
8. Properties (`@property`)

## Documentation math (GitHub-rendered markdown)
The theory documents under `docs/` are read through GitHub's markdown viewer. Its markdown processor runs over math content before MathJax sees it and applies backslash-escape and emphasis processing, corrupting LaTeX (it strips the backslash off `\#`, `\,`, `\;`, collapses the `\\` row separator in matrices to a single `\`, eats underscores it reads as emphasis, and treats `<` as an HTML tag). The fix is to keep math content literal by putting it in code-span / code-fence contexts:
- Inline math: use the protected `` $`...`$ `` (dollar-backtick) delimiter, never bare `$...$`.
- Display math: use a ` ```math ` fenced code block, never bare `$$...$$`. The fence preserves `\\`, `\,`, `\;` and matrix/`cases`/`aligned` row separators intact.
- For multi-line display derivations, wrap the body in `\begin{aligned} ... \end{aligned}` (align on `&=`); GitHub does not honor top-level `\\` line breaks outside such an environment.
- Inside a ` ```math ` fence, never end a source line with the `\\` row separator: GitHub appends a spurious third backslash to a line-final `\\`, breaking `aligned`/`cases`. Put `\\` at the **start** of the continuation line instead (e.g. a line beginning `\\ &= ...`). A `\\` in the middle of a single source line (as in one-line `\begin{pmatrix}...\\...\end{pmatrix}`) is fine.

These same files are also built by Sphinx (`myst_nb`), whose `dollarmath` expects `$...$` / `$$...$$` and would break on the GitHub forms. A `source-read` hook in `sphinx/source/conf.py` (`github_math_to_myst`) rewrites `` $`...`$ `` to `$...$` and ` ```math ` fences to `$$...$$` at build time, so the source stays GitHub-flavored while Sphinx still renders it. Keep that hook in sync if the GitHub math conventions change.
