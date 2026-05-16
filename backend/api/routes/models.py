"""
Model management API routes.
"""

import os
import shutil
import asyncio
from typing import List, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from pydantic import BaseModel
from datetime import datetime

router = APIRouter()

MODEL_DIR = "./model"


class ModelInfo(BaseModel):
    """Model information."""
    name: str
    path: str
    size_mb: float
    created_at: str
    env_name: Optional[str] = None
    episode: Optional[int] = None


def parse_model_name(filename: str) -> dict:
    """Parse model filename to extract info."""
    # Expected format: PPO_{env_name}_{episode}.pth
    info = {"env_name": None, "episode": None}
    
    try:
        if filename.startswith("PPO_") and filename.endswith(".pth"):
            parts = filename[4:-4]  # Remove PPO_ and .pth
            if "_" in parts:
                last_underscore = parts.rfind("_")
                info["env_name"] = parts[:last_underscore]
                info["episode"] = int(parts[last_underscore + 1:])
    except Exception:
        pass
    
    return info


def _list_models_sync(include_checkpoints: bool = True, limit: Optional[int] = None) -> List[ModelInfo]:
    """List all saved models, including training checkpoints."""
    models = []
    
    # Scan main model directory
    if os.path.exists(MODEL_DIR):
        for filename in os.listdir(MODEL_DIR):
            if filename.endswith(".pth"):
                filepath = os.path.join(MODEL_DIR, filename)
                stat = os.stat(filepath)
                
                parsed = parse_model_name(filename)
                
                models.append(ModelInfo(
                    name=filename,
                    path=filepath,
                    size_mb=round(stat.st_size / (1024 * 1024), 2),
                    created_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    env_name=parsed["env_name"],
                    episode=parsed["episode"]
                ))
    else:
        os.makedirs(MODEL_DIR, exist_ok=True)
    
    if include_checkpoints and os.path.exists("./training_state"):
        training_state_dir = "./training_state"
        for filename in os.listdir(training_state_dir):
            if filename.endswith("_checkpoint.pth") and not filename.endswith("_stage1_checkpoint.pth"):
                filepath = os.path.join(training_state_dir, filename)
                stat = os.stat(filepath)
                
                # Extract session ID from checkpoint filename
                session_id = filename.replace("_checkpoint.pth", "")
                
                models.append(ModelInfo(
                    name=f"Session {session_id} (Checkpoint)",
                    path=filepath,
                    size_mb=round(stat.st_size / (1024 * 1024), 2),
                    created_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    env_name="Training Checkpoints",
                    episode=None
                ))

    # Sort by creation time, newest first
    models.sort(key=lambda x: x.created_at, reverse=True)
    if limit:
        models = models[:limit]

    return models


@router.get("/", response_model=List[ModelInfo])
async def list_models(
    include_checkpoints: bool = Query(True, description="Include training_state checkpoints"),
    limit: Optional[int] = Query(None, ge=1, le=1000, description="Maximum number of models to return"),
):
    """List all saved models, including training checkpoints."""
    return await asyncio.to_thread(_list_models_sync, include_checkpoints, limit)


@router.get("/{model_name}")
async def get_model_info(model_name: str):
    """Get information about a specific model."""
    filepath = os.path.join(MODEL_DIR, model_name)
    
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Model not found")
    
    stat = os.stat(filepath)
    parsed = parse_model_name(model_name)
    
    return ModelInfo(
        name=model_name,
        path=filepath,
        size_mb=round(stat.st_size / (1024 * 1024), 2),
        created_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
        env_name=parsed["env_name"],
        episode=parsed["episode"]
    )


@router.post("/upload")
async def upload_model(file: UploadFile = File(...)):
    """Upload a model file."""
    if not file.filename.endswith(".pth"):
        raise HTTPException(status_code=400, detail="Only .pth files are allowed")
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    filepath = os.path.join(MODEL_DIR, file.filename)
    
    try:
        with open(filepath, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return {
            "status": "success",
            "message": f"Model uploaded successfully",
            "path": filepath,
            "size_mb": round(len(content) / (1024 * 1024), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{model_name}")
async def delete_model(model_name: str):
    """Delete a model file."""
    filepath = os.path.join(MODEL_DIR, model_name)
    
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Model not found")
    
    try:
        os.remove(filepath)
        return {"status": "success", "message": f"Model {model_name} deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{model_name}/copy")
async def copy_model(
    model_name: str,
    new_name: str = Query(..., description="New model name")
):
    """Copy a model file with a new name."""
    source_path = os.path.join(MODEL_DIR, model_name)
    
    if not os.path.exists(source_path):
        raise HTTPException(status_code=404, detail="Model not found")
    
    if not new_name.endswith(".pth"):
        new_name += ".pth"
    
    dest_path = os.path.join(MODEL_DIR, new_name)
    
    if os.path.exists(dest_path):
        raise HTTPException(status_code=400, detail="Target name already exists")
    
    try:
        shutil.copy2(source_path, dest_path)
        return {
            "status": "success",
            "message": f"Model copied to {new_name}",
            "path": dest_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/by-env/{env_name}")
async def get_models_by_env(env_name: str):
    """Get all models for a specific environment."""
    if not os.path.exists(MODEL_DIR):
        return {"models": []}
    
    models = []
    for filename in os.listdir(MODEL_DIR):
        if filename.endswith(".pth"):
            parsed = parse_model_name(filename)
            if parsed["env_name"] == env_name:
                filepath = os.path.join(MODEL_DIR, filename)
                stat = os.stat(filepath)
                
                models.append(ModelInfo(
                    name=filename,
                    path=filepath,
                    size_mb=round(stat.st_size / (1024 * 1024), 2),
                    created_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    env_name=parsed["env_name"],
                    episode=parsed["episode"]
                ))
    
    # Sort by episode
    models.sort(key=lambda x: x.episode or 0)
    
    return {"env_name": env_name, "models": models}
