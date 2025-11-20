import os
import io
import logging
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np

# Third-party models
from gfpgan import GFPGANer
from rembg import remove

# ---- Config ----
MODEL_PATH = os.getenv("GFPGAN_MODEL_PATH", "experiments/pretrained_models/GFPGANv1.4.pth")
UPSCALE = int(os.getenv("GFPGAN_UPSCALE", "2"))
ARCH = os.getenv("GFPGAN_ARCH", "clean")
CHANNEL_MULTIPLIER = int(os.getenv("GFPGAN_CHANNEL_MULTIPLIER", "2"))

APP_NAME = "remove-background-gfpgan"
VERSION = "1.2"
DEVELOPER = "mrrakib5007"

# ---- Logging ----
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(APP_NAME)

# ---- App ----
app = FastAPI(title=APP_NAME)

# Allow all origins for local frontend (change for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load GFPGAN restorer ----
try:
    logger.info("Loading GFPGAN model from: %s", MODEL_PATH)
    restorer = GFPGANer(
        model_path=MODEL_PATH,
        upscale=UPSCALE,
        arch=ARCH,
        channel_multiplier=CHANNEL_MULTIPLIER
    )
    logger.info("GFPGAN loaded successfully.")
except Exception as e:
    logger.exception("Failed to load GFPGAN model. The /enhance endpoint will error.")
    restorer = None  # we'll raise errors later if used

# ---- Routes ----
@app.get("/", response_class=JSONResponse)
async def root():
    """Health / status endpoint."""
    status = {
        "status": "server is running",
        "version": VERSION,
        "developer": DEVELOPER,
        "gfpgan_loaded": bool(restorer)
    }
    return status


@app.post("/enhance")
async def enhance_image(image: UploadFile = File(...)):
    """Enhance faces using GFPGAN. Returns PNG image."""
    if restorer is None:
        raise HTTPException(status_code=503, detail="GFPGAN model not loaded on server.")

    if image.content_type.split("/")[0] != "image":
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    contents = await image.read()
    try:
        input_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not open image file.")

    img_np = np.array(input_image)

    try:
        # GFPGAN returns cropped_faces, restored_faces, restored_img (uint8 numpy array)
        cropped_faces, restored_faces, restored_img = restorer.enhance(img_np, has_aligned=False, only_center_face=False, paste_back=True)
    except TypeError:
        # Some GFPGAN versions use a simpler signature; try fallback
        cropped_faces, restored_faces, restored_img = restorer.enhance(img_np)

    out_img = Image.fromarray(restored_img)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/remove-background")
async def remove_background(image: UploadFile = File(...), keep_alpha: Optional[bool] = True):
    """Remove image background using rembg. Returns PNG with alpha."""
    if image.content_type.split("/")[0] != "image":
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    contents = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGBA")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not open image file.")

    try:
        # rembg.remove accepts a numpy array or bytes depending on version.
        result_np = remove(np.array(pil_img))
        out_img = Image.fromarray(result_np)
    except Exception as e:
        logger.exception("rembg failed")
        raise HTTPException(status_code=500, detail=f"Background removal failed: {e}")

    # If user doesn't want alpha, composite over white background
    if not keep_alpha:
        bg = Image.new("RGB", out_img.size, (255, 255, 255))
        bg.paste(out_img, mask=out_img.split()[3])  # 3 is alpha
        out_img = bg

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")

