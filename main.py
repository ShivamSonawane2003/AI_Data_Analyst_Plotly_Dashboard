
from fastapi import FastAPI, UploadFile, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from data_loader import load_file
from analysis import generate_charts, summary, ai_data_analysis
from llm_insights import generate_insights, get_available_models
from fastapi.responses import JSONResponse

app = FastAPI(title="AI Data Analyst Dashboard")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    # Fetch available models for dropdown
    models, error = get_available_models()
    model_list = [m['name'] for m in models] if models else []
    
    return templates.TemplateResponse("index.html", {
        "request": request,
        "available_models": model_list,
        "models_error": error
    })

@app.get("/api/models")
def list_models():
    """List all available Ollama models"""
    models, error = get_available_models()
    if error:
        return JSONResponse(
            status_code=503,
            content={"error": error, "models": []}
        )
    return JSONResponse(content={"models": models, "count": len(models)})

@app.post("/upload", response_class=HTMLResponse)
async def upload(request: Request, file: UploadFile, model: str = Form("")):
    df = load_file(file)
    summ = summary(df)
    
    # Get available models for dropdown
    models, error = get_available_models()
    model_list = [m['name'] for m in models] if models else []
    
    # Use selected model or default
    selected_model = model if model else None
    
    # AI-powered data analysis
    ai_analysis = ai_data_analysis(df, selected_model)
    
    # Generate comprehensive charts
    charts = generate_charts(df)
    
    # Generate insights with selected model
    insights = generate_insights(summ, selected_model)

    return templates.TemplateResponse("index.html", {
        "request": request,
        "summary": summ,
        "charts": charts,
        "insights": insights,
        "ai_analysis": ai_analysis,
        "filename": file.filename,
        "available_models": model_list,
        "selected_model": selected_model,
        "models_error": error
    })
