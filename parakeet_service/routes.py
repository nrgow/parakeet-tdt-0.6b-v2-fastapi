from __future__ import annotations
import asyncio
import tempfile
from pathlib import Path
from collections import defaultdict

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status, Request, Form

from .audio import ensure_mono_16k, schedule_cleanup
from .model import _to_builtin
from .schemas import TranscriptionResponse
from .config import BATCH_SIZE, logger

from parakeet_service.model import reset_fast_path
from parakeet_service.chunker import vad_chunk_lowmem_tensors


router = APIRouter(tags=["speech"])

async def _transcribe_impl(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile,
    *,
    include_timestamps: bool,
    should_chunk: bool,
) -> TranscriptionResponse:
    # Create temp file with appropriate extension
    suffix = Path(file.filename or "").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
    
    # Stream upload directly to processing with cancellation handling
    try:
        # Use FFmpeg for MP3 files to fix header issues
        # Create temp MP3 file if needed
        mp3_tmp_path = None
        if suffix.lower() == ".mp3":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as mp3_tmp:
                mp3_tmp_path = Path(mp3_tmp.name)
            # Write entire MP3 to temporary file
            with open(mp3_tmp_path, "wb") as f:
                while True:
                    try:
                        chunk = await file.read(1024 * 1024)
                    except asyncio.CancelledError:
                        logger.warning("File upload cancelled during MP3 saving")
                        raise
                    if not chunk:
                        break
                    f.write(chunk)
            
            # Update FFmpeg command to read from file
            ffmpeg_cmd = [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-i", str(mp3_tmp_path),
                "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
                "-f", "wav", str(tmp_path)
            ]
        else:
            ffmpeg_cmd = None
            # For non-MP3, stream directly to file
            with open(tmp_path, "wb") as f:
                while True:
                    try:
                        chunk = await file.read(1024 * 1024)
                    except asyncio.CancelledError:
                        logger.warning("File upload cancelled during processing")
                        raise
                    if not chunk:
                        break
                    f.write(chunk)
        
        # Run FFmpeg if processing MP3
        if ffmpeg_cmd:
            process = await asyncio.create_subprocess_exec(
                *ffmpeg_cmd,
                stdout=asyncio.subprocess.DEVNULL,  # We don't need stdout
                stderr=asyncio.subprocess.PIPE
            )
            
            # Read stderr in real-time
            stderr_lines = []
            while True:
                line = await process.stderr.readline()
                if not line:
                    break
                line_str = line.decode().strip()
                stderr_lines.append(line_str)
                logger.debug(f"FFmpeg: {line_str}")
            
            # Wait for process to finish
            return_code = await process.wait()
            stderr_str = "\n".join(stderr_lines)
            
            if return_code != 0:
                logger.error(f"FFmpeg failed with return code {return_code}")
                logger.error(f"FFmpeg error output: {stderr_str}")
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=f"Invalid audio format: {stderr_str[:200]}"
                )
            else:
                logger.debug(f"FFmpeg completed successfully")
    except asyncio.CancelledError:
        # Clean up temporary files if processing was cancelled
        if tmp_path.exists():
            tmp_path.unlink()
        if mp3_tmp_path and mp3_tmp_path.exists():
            mp3_tmp_path.unlink()
        raise
    except BrokenPipeError:
        logger.error("FFmpeg process terminated unexpectedly")
        if tmp_path.exists():
            tmp_path.unlink()
        if mp3_tmp_path and mp3_tmp_path.exists():
            mp3_tmp_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Audio processing failed due to FFmpeg crash"
        )
    finally:
        await file.close()

    # Process audio to ensure mono 16kHz
    original, to_model = await asyncio.to_thread(ensure_mono_16k, tmp_path)

    # Avoid chunking overhead for short inputs (VAD + temp writes dominate).
    duration_s = None
    try:
        import soundfile as sf
        with sf.SoundFile(to_model) as snd:
            duration_s = len(snd) / float(snd.samplerate or 1)
    except Exception:
        duration_s = None

    do_chunk = should_chunk and (duration_s is None or duration_s > 75)
    if do_chunk:
        audio_chunks = await asyncio.to_thread(vad_chunk_lowmem_tensors, to_model)
        # Fallback to file-based input if chunker returns nothing for some reason.
        transcribe_input = audio_chunks if audio_chunks else [str(to_model)]
    else:
        transcribe_input = [str(to_model)]

    in_memory = bool(transcribe_input) and not isinstance(transcribe_input[0], str)
    logger.info("transcribe(): sending %d chunk(s) to ASR (in_memory=%s)", len(transcribe_input), in_memory)

    # Clean up all temporary files
    cleanup_files = [original, to_model]
    if mp3_tmp_path:
        cleanup_files.append(mp3_tmp_path)
    schedule_cleanup(background_tasks, *cleanup_files)

    # 2 – run ASR
    model = request.app.state.asr_model

    try:
        batch_size = min(max(1, BATCH_SIZE), max(1, len(transcribe_input)))
        outs = await asyncio.to_thread(
            model.transcribe,
            transcribe_input,
            batch_size=batch_size,
            timestamps=include_timestamps,
        )
        if (
          not include_timestamps                     # switch back to model fast-path if timestamps turned off
          and getattr(model.cfg.decoding, "compute_timestamps", False)
        ):
          reset_fast_path(model)                    
    except RuntimeError as exc:
        logger.exception("ASR failed")
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=str(exc)) from exc

    if isinstance(outs, tuple):
      outs = outs[0]
    texts = []
    ts_agg = [] if include_timestamps else None
    merged = defaultdict(list)

    for h in outs:
        texts.append(getattr(h, "text", str(h)))
        if include_timestamps:
            for k, v in _to_builtin(getattr(h, "timestamp", {})).items():
                merged[k].extend(v)           # concat lists

    merged_text = " ".join(texts).strip()
    timestamps  = dict(merged) if include_timestamps else None

    logger.info(
        "Transcription complete (include_timestamps=%s): %s",
        include_timestamps,
        merged_text,
    )

    return TranscriptionResponse(text=merged_text, timestamps=timestamps)


@router.get("/healthz", summary="Liveness/readiness probe")
def health():
    return {"status": "ok"}


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file",
)
@router.post(
    "/audio/transcriptions",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file",
)
async def transcribe_audio(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., media_type="audio/*"),
    include_timestamps: bool = Form(
        False, description="Return char/word/segment offsets",
    ),
    should_chunk: bool = Form(True,
        description="If true (default), split long audio into "
                    "~60s VAD-aligned chunks for batching"),
):
    return await _transcribe_impl(
        request,
        background_tasks,
        file,
        include_timestamps=include_timestamps,
        should_chunk=should_chunk,
    )


@router.post(
    "/transcribe_no_vad",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file (no server-side VAD)",
)
@router.post(
    "/audio/transcriptions_no_vad",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file (no server-side VAD)",
)
async def transcribe_audio_no_vad(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., media_type="audio/*"),
    include_timestamps: bool = Form(False, description="Return char/word/segment offsets"),
):
    return await _transcribe_impl(
        request,
        background_tasks,
        file,
        include_timestamps=include_timestamps,
        should_chunk=False,
    )

@router.get("/debug/cfg")
def show_cfg(request: Request):
    from omegaconf import OmegaConf
    model = request.app.state.asr_model         
    yaml_str = OmegaConf.to_yaml(model.cfg, resolve=True) 
    return yaml_str
