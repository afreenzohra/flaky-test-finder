"""FastAPI backend.

Run:  python main.py        (or)   uvicorn main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from agents.report_generator import report_to_csv, report_to_pdf
from graph.workflow import run_workflow
from services.data_processor import SAMPLE_PATH
from services.llm import llm_available

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Flaky Test Finder API", version="1.0.0",
              description="LangGraph-powered flaky test detection and reliability reporting.")


def _public(state: dict) -> dict:
    report = state["report"]
    return {**report, "report_files": state.get("report_paths", {})}


def _run(**inputs) -> dict:
    state = run_workflow(write_files=False, **inputs)
    if state["report"]["status"] == "invalid_input":
        raise HTTPException(status_code=422, detail={"message": "Invalid test result data",
                                                     "errors": state["report"]["errors"]})
    return state


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_configured": llm_available()}  # never returns the key itself


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), min_runs: int = Query(5, ge=2, le=100),
                  use_llm: bool = Query(False)) -> JSONResponse:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (10 MB max).")
    state = _run(raw_content=content, filename=file.filename or "", min_runs=min_runs, use_llm=use_llm)
    return JSONResponse(_public(state))


@app.get("/analyze/sample")
def analyze_sample(min_runs: int = Query(5, ge=2, le=100), use_llm: bool = Query(False)) -> JSONResponse:
    state = _run(source_path=str(SAMPLE_PATH), min_runs=min_runs, use_llm=use_llm)
    return JSONResponse(_public(state))


@app.post("/report")
async def report(file: UploadFile = File(...), format: str = Query("csv", pattern="^(csv|pdf)$"),
                 min_runs: int = Query(5, ge=2, le=100)) -> Response:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (10 MB max).")
    state = _run(raw_content=content, filename=file.filename or "", min_runs=min_runs)
    if format == "pdf":
        return Response(report_to_pdf(state["report"]), media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="flaky_report.pdf"'})
    return Response(report_to_csv(state["report"]), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="flaky_report.csv"'})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
