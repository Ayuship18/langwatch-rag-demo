# Screenshots

This folder is where trace/dashboard screenshots go once you've run the app
with a real `LANGWATCH_API_KEY` and asked it a few questions.

Suggested screenshots to add here (and then reference from the main README):

- `langwatch-trace.png` - a single trace in the LangWatch dashboard showing
  the `RetrieveKnowledgeBaseChunks` and `OllamaGenerate` spans.
- `streamlit-app.png` - the Streamlit chat UI with the retrieval debug panel
  open in the sidebar.
- `eval-results.png` (optional) - terminal output of `python evaluate.py`.

Once added, update `README.md`'s "Observability" section to embed the image:

```markdown
![LangWatch trace](screenshots/langwatch-trace.png)
```
