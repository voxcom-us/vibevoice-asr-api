#!/usr/bin/env python
"""
VibeVoice ASR API Server - OpenAI-compatible ASR API with batching
"""

import asyncio
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from torch import device as Device
from vibevoice.modular.modeling_vibevoice_asr import \
    VibeVoiceASRForConditionalGeneration
from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

load_dotenv()

# Configure loguru logger
logger.remove()  # Remove default handler
logger.add(
    lambda msg: print(msg, end=""),  # Console output
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    colorize=True,
    level="INFO"
)

# Configuration constants
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "100"))  # 100MB default
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "300"))  # 5 min default
ALLOWED_AUDIO_FORMATS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".webm"}

# Global state
asr_model = None
batch_queue = []
batch_lock = asyncio.Lock()
batch_event = asyncio.Event()
shutdown_event = asyncio.Event()


class ASRRequest:
    """Request object for batching with tracking"""

    def __init__(self, audio_path: str, response_format: str, request_id: str):
        self.request_id = request_id
        self.audio_path = audio_path
        self.response_format = response_format
        self.future = asyncio.Future()
        self.created_at = time.time()


class VibeVoiceASRModel:
    """ASR model wrapper with batching support"""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        batch_size: int = 4,
        batch_timeout: float = 0.1,
    ):
        logger.info(f"Loading VibeVoice ASR model from {model_path}")

        # Load processor
        self.processor = VibeVoiceASRProcessor.from_pretrained(
            model_path,
            language_model_pretrained_name="Qwen/Qwen2.5-7B"
        )

        # Load model
        logger.info(f"Using attention implementation: {attn_implementation}")

        model_kwargs = {
            "dtype": dtype,
            "attn_implementation": attn_implementation,
            "trust_remote_code": True,
        }

        # Handle device mapping
        if device == "auto":
            model_kwargs["device_map"] = "auto"

        self.model = VibeVoiceASRForConditionalGeneration.from_pretrained(
            model_path,
            **model_kwargs
        )

        # Move to specific device if not using auto device mapping
        if device != "auto":
            target_device = Device(device)
            self.model = self.model.to(target_device)  # type: ignore[arg-type]
            self.device = target_device
        else:
            self.device = next(self.model.parameters()).device
        self.dtype = dtype
        self.model.eval()

        self.batch_size = batch_size
        self.batch_timeout = batch_timeout

        logger.success(f"Model loaded successfully on {self.device}")
        logger.info(f"Batch configuration: size={batch_size}, timeout={batch_timeout}s")

    def transcribe_batch(self, audio_files: List[str]) -> List[Dict[str, Any]]:
        """Transcribe a batch of audio files"""

        # Process audio
        inputs = self.processor(
            audio=audio_files,  # type: ignore[arg-type]
            sampling_rate=None,
            return_tensors="pt",
            padding=True,
            add_generation_prompt=True
        )

        # Move to device
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}

        # Generate
        generation_config = {
            "max_new_tokens": 32768,
            "pad_token_id": self.processor.pad_id,
            "eos_token_id": self.processor.tokenizer.eos_token_id,  # type: ignore[union-attr]
            "do_sample": False,
        }

        start_time = time.time()

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **generation_config)

        generation_time = time.time() - start_time

        # Decode outputs
        results = []
        input_length = inputs['input_ids'].shape[1]

        for i, audio_file in enumerate(audio_files):
            # Get generated tokens
            generated_ids = output_ids[i, input_length:]

            # Remove padding
            eos_positions = (generated_ids == self.processor.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]  # type: ignore[union-attr]
            if len(eos_positions) > 0:
                generated_ids = generated_ids[:eos_positions[0] + 1]

            generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)

            # Parse structured output
            try:
                segments = self.processor.post_process_transcription(generated_text)
            except Exception:
                segments = []

            results.append({
                "file": audio_file,
                "text": generated_text,
                "segments": segments,
                "generation_time": generation_time / len(audio_files),
            })

        return results


def format_vibevoice_response(result: Dict[str, Any]) -> Dict[str, Any]:
    """Format result to VibeVoice format with speaker diarization"""

    # Filter out non-speech segments (like [Silence], [Music], etc.) from text
    speech_segments = [
        seg.get("text", "").strip()
        for seg in result["segments"]
        if seg.get("text", "").strip() and not (
            seg.get("text", "").strip().startswith("[") and
            seg.get("text", "").strip().endswith("]")
        )
    ]
    clean_text = " ".join(speech_segments)

    return {
        "output": result["text"],  # Raw output from model
        "text": clean_text,  # Clean text without non-speech segments
        "segments": result["segments"],  # All segments including non-speech
        "generation_time": result["generation_time"],
    }


async def batch_processor():
    """Background task to process batched requests with graceful shutdown"""
    global batch_queue, asr_model

    assert asr_model is not None, "ASR model must be loaded before batch processor starts"

    logger.info("Batch processor started")

    while not shutdown_event.is_set():
        try:
            # Wait for requests or timeout
            await asyncio.wait_for(batch_event.wait(), timeout=asr_model.batch_timeout)
        except asyncio.TimeoutError:
            pass

        # Check for shutdown signal
        if shutdown_event.is_set():
            logger.info("Shutdown signal received, draining queue...")
            break

        async with batch_lock:
            if not batch_queue:
                batch_event.clear()
                continue

            # Get batch
            current_batch = batch_queue[:asr_model.batch_size]
            batch_queue = batch_queue[asr_model.batch_size:]

            if not batch_queue:
                batch_event.clear()

        # Process batch
        try:
            audio_files = [req.audio_path for req in current_batch]
            request_ids = [req.request_id for req in current_batch]
            logger.info(f"Processing batch of {len(current_batch)} request(s): {request_ids}")

            results = asr_model.transcribe_batch(audio_files)

            # Set results
            for req, result in zip(current_batch, results):
                if not req.future.done():
                    wait_time = time.time() - req.created_at
                    logger.debug(f"Request {req.request_id} completed in {wait_time:.2f}s")
                    req.future.set_result(result)

            logger.success(f"Batch completed: {len(current_batch)} transcription(s)")

        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            # Set exception for all requests in batch
            for req in current_batch:
                if not req.future.done():
                    req.future.set_exception(e)

    # Drain remaining queue on shutdown
    async with batch_lock:
        if batch_queue:
            logger.info(f"Draining {len(batch_queue)} remaining request(s)...")
            for req in batch_queue:
                if not req.future.done():
                    req.future.set_exception(Exception("Server is shutting down"))
            batch_queue.clear()

    logger.info("Batch processor stopped")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events with graceful shutdown"""
    global asr_model

    # Startup
    logger.info("Starting ASR API server...")

    # Get config from environment or use defaults
    model_path = os.getenv("MODEL_PATH", "microsoft/VibeVoice-ASR")

    # Auto-detect best available device
    default_device = "cpu"
    if torch.cuda.is_available():
        default_device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        default_device = "mps"

    device = os.getenv("DEVICE", default_device)
    attn_impl = os.getenv("ATTN_IMPLEMENTATION", "sdpa")
    batch_size = int(os.getenv("BATCH_SIZE", "4"))
    batch_timeout = float(os.getenv("BATCH_TIMEOUT", "0.1"))

    asr_model = VibeVoiceASRModel(
        model_path=model_path,
        device=device,
        attn_implementation=attn_impl,
        batch_size=batch_size,
        batch_timeout=batch_timeout,
    )

    # Start batch processor
    processor_task = asyncio.create_task(batch_processor())

    logger.info("ASR API server ready")

    yield

    # Graceful shutdown
    logger.info("Shutting down ASR API server...")
    shutdown_event.set()

    # Wait for batch processor to finish (with timeout)
    try:
        await asyncio.wait_for(processor_task, timeout=10.0)
    except asyncio.TimeoutError:
        logger.warning("Batch processor shutdown timed out")

    logger.info("ASR API server stopped")


# Create FastAPI app
app = FastAPI(
    title="VibeVoice ASR API",
    description="OpenAI-compatible ASR API with speaker diarization",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Enhanced health check endpoint with system info"""
    device_info = {}
    device_type = "cpu"

    if torch.cuda.is_available():
        device_type = "cuda"
        device_info = {
            "type": "cuda",
            "memory_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
            "memory_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
        }
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_type = "mps"
        device_info = {
            "type": "mps",
            "available": True
        }
    else:
        device_info = {
            "type": "cpu"
        }

    return {
        "status": "healthy" if asr_model is not None else "initializing",
        "model_loaded": asr_model is not None,
        "queue_depth": len(batch_queue),
        "device": device_type,
        "device_info": device_info,
        "batch_config": {
            "size": asr_model.batch_size if asr_model else 0,
            "timeout": asr_model.batch_timeout if asr_model else 0
        }
    }


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form(default="vibevoice-asr"),
    temperature: float = Form(default=0.0),
):
    """
    Transcription endpoint with speaker diarization

    Args:
        file: Audio file to transcribe
        model: Model to use (ignored, always uses VibeVoice-ASR)
        temperature: Sampling temperature (ignored for now)

    Returns:
        Transcription with timestamps and speaker diarization
    """
    # Generate request ID for tracking
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] New transcription request: {file.filename}")

    # Check if model is loaded
    if asr_model is None:
        logger.error(f"[{request_id}] Model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Validate filename
    filename = file.filename or "audio.wav"
    file_ext = Path(filename).suffix.lower()

    if file_ext not in ALLOWED_AUDIO_FORMATS:
        logger.warning(f"[{request_id}] Invalid format: {file_ext}")
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format: {file_ext}. Allowed: {', '.join(ALLOWED_AUDIO_FORMATS)}"
        )

    # Save uploaded file with size validation
    tmp_path = None
    try:
        # Read file content
        content = await file.read()
        file_size_mb = len(content) / (1024 * 1024)

        # Validate file size
        if file_size_mb > MAX_FILE_SIZE_MB:
            logger.warning(f"[{request_id}] File too large: {file_size_mb:.2f}MB")
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file_size_mb:.2f}MB (max: {MAX_FILE_SIZE_MB}MB)"
            )

        logger.debug(f"[{request_id}] File size: {file_size_mb:.2f}MB")

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Failed to save file: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to save audio file: {e}")

    # Create request and add to queue
    asr_request = ASRRequest(tmp_path, "vibevoice", request_id)

    try:
        async with batch_lock:
            batch_queue.append(asr_request)
            batch_event.set()
            logger.debug(f"[{request_id}] Added to queue (depth: {len(batch_queue)})")

        # Wait for result with timeout
        try:
            result = await asyncio.wait_for(
                asr_request.future,
                timeout=REQUEST_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            logger.error(f"[{request_id}] Request timed out after {REQUEST_TIMEOUT_SECONDS}s")
            raise HTTPException(
                status_code=504,
                detail=f"Transcription timeout ({REQUEST_TIMEOUT_SECONDS}s)"
            )
        except Exception as e:
            logger.error(f"[{request_id}] Transcription failed: {e}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

        # Log completion
        total_time = time.time() - start_time
        logger.info(f"[{request_id}] Completed in {total_time:.2f}s")

        # Format response
        return format_vibevoice_response(result)

    finally:
        # Guaranteed cleanup of temp file
        if tmp_path:
            try:
                Path(tmp_path).unlink()
                logger.debug(f"[{request_id}] Cleaned up temp file")
            except Exception as e:
                logger.warning(f"[{request_id}] Failed to delete temp file: {e}")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "VibeVoice ASR API",
        "endpoints": {
            "transcription": "/v1/audio/transcriptions",
            "health": "/health",
        }
    }


def main():
    # Get configuration from environment variables
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))

    # Run server
    uvicorn.run(
        app,
        host=host,
        port=port,
    )


if __name__ == "__main__":
    main()
