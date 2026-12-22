"""Web UI and JSON API (``pixel-patrol-web``; needs the ``web`` extra).

* :mod:`.app`: FastAPI app serving the map page, the API and the reports.
* :mod:`.schemas`: validation of browser requests and their translation into pipeline runs.
* :mod:`.jobs`: background job queue with persisted state.
* :mod:`.runners`: the real pipeline runner and a fake one for UI tests.
* :mod:`.server`: the command-line entry point.
"""
