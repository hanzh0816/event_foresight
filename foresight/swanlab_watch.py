"""One local SwanBoard for all training runs, including runs started later."""

import argparse
import os
from pathlib import Path

from .swanlab_store import PROJECT, registry_lock, shared_log_dir

# SwanBoard polls points on existing plots, but loads the experiment list and
# chart sources only on page load. Leave individual experiment pages alone.
_DISCOVERY = """
<script>
const initialRevision = "__REVISION__";
async function discover() {
  try {
    if (document.hidden || !["/", "/charts"].includes(location.pathname)) return;
    const response = await fetch("/api/foresight/revision", {cache: "no-store"});
    if (response.ok && await response.json() !== initialRevision) location.reload();
  } catch (error) {
    // Retry after a temporary SSH tunnel interruption.
  } finally {
    setTimeout(discover, 5000);
  }
}
setTimeout(discover, 5000);
</script>
"""


def dashboard(directory):
    lock = registry_lock(directory)
    # SwanBoard captures SWANLAB_LOG_DIR at import time.
    os.environ["SWANLAB_LOG_DIR"] = str(directory)
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from peewee import fn
    from swanboard.app import app as board
    from swanboard.db import Experiment, Project, Source, Tag, connect
    from swanboard.settings import INDEX

    with lock:
        connect(path=str(directory), autocreate=True)
        project = Project.init(PROJECT)
        # Skip SwanBoard's legacy chart migration on a brand new database.
        # It otherwise fails when the dashboard opens before the first point.
        if not Tag.select().exists():
            Project.update(charts=1).where(Project.id == project.id).execute()
    index = Path(INDEX).read_text(encoding="utf-8")
    app = FastAPI(openapi_url=None)

    @app.get("/api/foresight/revision")
    def revision():
        # Indexed lookups also catch a run's first metric arriving after init.
        run = Experiment.select(fn.MAX(Experiment.id)).scalar()
        source = Source.select(fn.MAX(Source.id)).scalar()
        return f"{run}:{source}"

    @app.get("/")
    @app.get("/charts")
    def overview():
        script = _DISCOVERY.replace("__REVISION__", revision())
        return HTMLResponse(index.replace("</body>", script + "</body>"))

    app.mount("/", board)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5093)
    args = parser.parse_args()
    import uvicorn

    directory = shared_log_dir()
    app = dashboard(directory)
    print(f"SwanLab: http://127.0.0.1:{args.port}/charts  ({directory})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
