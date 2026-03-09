from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
import os
import uuid
import shutil
import torch 
import asyncio
from core.engine import VCEngine
from core.processor import AudioProcessor, TranslatorEngine

app = FastAPI(title="AI Voice Studio - Production Engine")

# Initialize Engines
engine = VCEngine()
translator = TranslatorEngine()

# Ensure System Directories
for folder in ["temp", "weights", "models"]:
    os.makedirs(folder, exist_ok=True)

VOICE_MARKETPLACE = {
    "elon": {"name": "Elon Musk Style", "path": "weights/elon.pth"},
    "morgan": {"name": "Morgan Freeman", "path": "weights/freeman.pth"},
    "anime": {"name": "Anime Girl", "path": "weights/anime.pth"}
}

@app.get("/marketplace")
async def get_marketplace_voices():
    return VOICE_MARKETPLACE

@app.post("/convert/")
async def convert_voice(
    file: UploadFile = File(...),
    target_voice: str = Form("elon"),
    pitch: int = Form(0),
    effect: str = Form("none"),
    translate: bool = Form(False),
    source_lang: str = Form("de"), # Default German
    target_lang: str = Form("ne")  # Default Nepali
):
    job_id = str(uuid.uuid4())
    input_wav = f"temp/{job_id}_in.wav"
    processed_wav = f"temp/{job_id}_proc.wav"
    output_wav = f"temp/{job_id}_out.wav"

    with open(input_wav, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # --- SECTION 10.5: LANGUAGE TRANSLATION ---
        if translate:
            # 1. Translate German Audio -> Nepali Text
            text = translator.translate_text(input_wav, source_lang, target_lang)
            # 2. Generate Nepali Speech
            await translator.text_to_speech(text, target_lang, processed_wav)
            # Use this new translated audio for the next steps
            current_input = processed_wav
        else:
            current_input = input_wav

        # --- SECTION 4: VOICE CONVERSION ---
        model_info = VOICE_MARKETPLACE.get(target_voice, {"path": "weights/default.pth"})
        # Pass the audio (either original or translated) to the VC engine
        engine.process_voice(current_input, output_wav, pitch_shift=pitch, model_path=model_info["path"])

        # --- SECTION 10.9: EFFECTS ---
        if effect != "none":
            engine.apply_ai_effects(output_wav, effect)

        return FileResponse(output_wav, media_type="audio/wav", filename="converted_voice.wav")

    except Exception as e:
        print(f"Server Error: {str(e)}")
        return {"error": f"Transformation Failed: {str(e)}"}

@app.get("/")
async def status():
    return {"status": "AI Voice Studio Online", "gpu_active": torch.cuda.is_available()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)