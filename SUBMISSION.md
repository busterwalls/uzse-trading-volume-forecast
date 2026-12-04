# Set up, check, and submit

Use Python 3.12. Open a terminal in this folder.

```bash
python -m venv .venv
```

| System | Activate environment |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Linux/macOS | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
python -m playwright install chromium
python -m pip install jupyterlab ipykernel
python -m jupyterlab
```

Select this environment for `notebooks/project.ipynb`. Run synchronous Playwright collection as a separate script/process from Jupyter, following Lecture 07, to avoid the notebook event-loop conflict. See FUNCTION_GUIDE.md for exact run commands and the optional existing-Chromium executable setting.

Implement missing functions and the selected-source adapter. Edit REPORT.md directly. Do not copy or rename a report file. The notebook imports code and displays evidence; written conclusions belong in REPORT.md. Complete `AI_USE.md`, including the no-AI declaration if applicable, a material-assistance log when relevant, and at least two specific independent verification examples. Document the source, schema/validation, and model-design decisions in `REPORT.md` §§1, 3 and 5. Keep raw browser evidence and resulting database/table/figure artifacts, excluding secrets and customer identities.

**Defense and integrity check:** Be ready to explain submitted code, trace an output to evidence, and implement a small course-aligned change without relying on an AI assistant during the defense. Maintain honest development records; commit history and redacted AI examples may provide context but cannot alone prove or disprove AI use. Do not include credentials, or private account access. See the published criteria in `RUBRIC.md`.

Run the public unit tests from this folder:

```bash
python -m unittest discover -s tests -p 'test_public.py' -v
```

Follow FUNCTION_GUIDE.md for the browser/integration check and complete raw-to-output replay. Unit tests alone do not prove that a browser ran, that a source is real, or that a forecast is valid. Before implementation, missing-function failures are expected. Restart the notebook kernel and run all cells in order after implementation.

Use the teacher's template to create a private repository accessible to the teacher. Follow the teacher's deadline and resubmission policy. Do not submit .venv, credentials, or caches. If raw evidence is too large for the repository, use the instructor's approved evidence hand-in area and commit its file manifest/hashes plus replay instructions. A forecast must remain traceable to submitted evidence.

If submission is performed via GitHub create a `submission` branch, commit your work, and open a pull request to `main` titled `Final Project — your_github_username`. Submit the PR URL and full final commit SHA to the LMS. Keep `main` as the starting version; do not merge before assessment.
If submission is performed via University LMS create zip with filename `Final Project — your_github_username.zip`. 
