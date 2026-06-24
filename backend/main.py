import time
import logging
import json
import base64
import asyncio
import websockets
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.schemas import AnalysisRequest, AnalysisResponse
import os
from groq import Groq
from app.schemas import MultilingualScamSchema
from app.services.gemini import analyze_transcript as gemini_analyze_transcript, provider_status, get_client

async def analyze_transcript(transcript: str, timeout: float = None) -> MultilingualScamSchema:
    return await gemini_analyze_transcript(transcript, timeout)

async def run_analysis(transcript: str) -> MultilingualScamSchema:
    try:
        res = await analyze_transcript(transcript)
        await broadcast_provider_status()
        return res
    except Exception as e:
        await broadcast_provider_status()
        raise e

# Configure application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("guardian_ai.main")


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Dashboard client connected. Total clients: {len(self.active_connections)}")
        try:
            await websocket.send_json({
                "type": "provider_status",
                "gemini": provider_status["gemini"],
                "groq": provider_status["groq"]
            })
        except Exception as e:
            logger.warning(f"Failed to send initial provider status: {e}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"Dashboard client disconnected. Total clients: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to send broadcast payload: {e}")
                disconnected.append(connection)
        for conn in disconnected:
            self.disconnect(conn)


manager = ConnectionManager()

async def broadcast_provider_status():
    await manager.broadcast({
        "type": "provider_status",
        "gemini": provider_status["gemini"],
        "groq": provider_status["groq"]
    })

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI Lifespan events handler.
    Performs startup verification of configuration settings.
    """
    logger.info("Initializing GuardianAI Security Pipeline...")
    if not settings.gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY is not configured! Scam analysis requests will fail. "
            "Please configure the key in environment variables or a .env file."
        )
    else:
        logger.info("GEMINI_API_KEY detected. Verifying SDK connection...")
        try:
            # Trigger lazy client verification
            get_client()
            logger.info("Google GenAI SDK client initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Google GenAI SDK: {e}")
    yield
    logger.info("Shutting down GuardianAI Security Pipeline...")

app = FastAPI(
    title="GuardianAI Multilingual Scam Detection Service",
    description=(
        "FastAPI high-performance backend that strictly analyzes running text transcripts "
        "for security threats and scam markers using Google Gemini 1.5 Flash structured outputs."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontends (e.g. browser extensions, dashboards, React/Next.js)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", tags=["System"])
async def health_check():
    """
    System health check endpoint.
    """
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "api_key_configured": bool(settings.gemini_api_key),
        "environment": settings.app_env,
    }


@app.websocket("/api/v1/ws/dashboard")
async def dashboard_websocket(websocket: WebSocket):
    """
    Stateful WebSocket endpoint for real-time security dashboard clients.
    Keeps connection active and registers clients in the ConnectionManager broadcast registry.
    """
    await manager.connect(websocket)
    try:
        while True:
            # Maintain active connection and listen for client-side closes
            await websocket.receive_text()
    except WebSocketDisconnect:
        logger.info("Dashboard client disconnected cleanly.")
    except Exception as e:
        logger.warning(f"Dashboard client connection closed with error: {e}")
    finally:
        manager.disconnect(websocket)

@app.post(
    "/api/v1/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Scam Detection"],
)
async def analyze(request: AnalysisRequest):
    """
    Analyzes a running text transcript buffer for scam markers and indicators.
    Enforces a strict Pydantic schema returned directly from the Google Gemini API.
    All descriptive fields are translated and output in English.
    """
    logger.info(f"Received analysis request. Transcript length: {len(request.transcript)} characters.")
    
    try:
        analysis_result = await run_analysis(request.transcript)
        
        await manager.broadcast({
            "type": "text_analyzed",
            "text": request.transcript,
            "analysis": analysis_result.model_dump()
        })
        
        return AnalysisResponse(
            success=True,
            data=analysis_result,
            error=None
        )
        
    except TimeoutError as e:
        logger.error(f"Analysis timed out: {e}")
        return JSONResponse(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"Timeout: The request to the upstream analysis service timed out. Details: {str(e)}"
            ).model_dump()
        )
        
    except ValueError as e:
        logger.error(f"Validation or value error: {e}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"Validation Failure: {str(e)}"
            ).model_dump()
        )
        
    except RuntimeError as e:
        logger.error(f"Gemini API runtime failure: {e}")
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"API Error: Upstream service failure. Details: {str(e)}"
            ).model_dump()
        )
        
    except Exception as e:
        logger.error(f"Unhandled pipeline exception: {e}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"Internal Server Error: An unexpected error occurred. Details: {str(e)}"
            ).model_dump()
        )

@app.post(
    "/api/v1/sms/incoming",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ingress Pipelines"],
)
async def incoming_sms(
    Body: str = Form(..., description="The message body sent by Twilio"),
    From: str = Form(None, description="The phone number that sent the message"),
    To: str = Form(None, description="The phone number that received the message"),
):
    """
    Ingress endpoint for incoming Twilio SMS text webhooks.
    Parses form-encoded SMS bodies, evaluates them against the Gemini safety pipeline,
    and returns a clean JSON success confirmation with structural details.
    """
    logger.info(f"Incoming SMS webhook triggered. From: {From}, To: {To}, length: {len(Body)}")
    try:
        analysis_result = await run_analysis(Body)
        
        await manager.broadcast({
            "type": "sms_received",
            "text": Body,
            "from": From,
            "to": To,
            "analysis": analysis_result.model_dump()
        })
        
        return AnalysisResponse(
            success=True,
            data=analysis_result,
            error=None
        )
    except TimeoutError as e:
        logger.error(f"SMS analysis timed out: {e}")
        return JSONResponse(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"Timeout: The request to the upstream analysis service timed out. Details: {str(e)}"
            ).model_dump()
        )
    except ValueError as e:
        logger.error(f"SMS analysis validation or value error: {e}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"Validation Failure: {str(e)}"
            ).model_dump()
        )
    except RuntimeError as e:
        logger.error(f"SMS analysis Gemini API runtime failure: {e}")
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"API Error: Upstream service failure. Details: {str(e)}"
            ).model_dump()
        )
    except Exception as e:
        logger.error(f"SMS analysis unhandled pipeline exception: {e}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=AnalysisResponse(
                success=False,
                data=None,
                error=f"Internal Server Error: An unexpected error occurred. Details: {str(e)}"
            ).model_dump()
        )


async def run_background_gemini_analysis(transcript: str):
    """
    Asynchronously invokes the Gemini safety analysis model.
    Prints and logs the evaluation results cleanly.
    """
    logger.info(f"Triggering background Gemini evaluation for current transcript buffer: {len(transcript)} chars.")
    try:
        analysis = await run_analysis(transcript)
        
        await manager.broadcast({
            "type": "scam_evaluation",
            "analysis": analysis.model_dump()
        })
        
        logger.info("==================================================")
        logger.info("          === GEMINI DETECTED SCAM RESULT ===      ")
        logger.info("==================================================")
        logger.info(f"  Is Scam:                      {analysis.is_scam}")
        logger.info(f"  Confidence Score:             {analysis.confidence_score}%")
        logger.info(f"  Scam Category:                {analysis.scam_category}")
        logger.info(f"  Detected Red Flags:           {', '.join(analysis.detected_red_flags) if analysis.detected_red_flags else 'None'}")
        logger.info(f"  English Translation Summary:  {analysis.english_translation_summary}")
        logger.info(f"  Recommended Action:           {analysis.recommended_action}")
        logger.info("==================================================")
    except Exception as e:
        logger.error(f"Background Gemini analysis failed: {e}")


async def receive_from_deepgram(dg_ws: websockets.WebSocketClientProtocol):
    """
    Asynchronous receiver task that listens to real-time transcription
    chunks from Deepgram, aggregates sentences, and triggers Gemini.
    """
    transcript_buffer = []
    try:
        async for message in dg_ws:
            data = json.loads(message)
            # Verify if this is transcription results
            if data.get("type") == "Results":
                is_final = data.get("is_final", False)
                alternatives = data.get("channel", {}).get("alternatives", [])
                if alternatives:
                    transcript_chunk = alternatives[0].get("transcript", "").strip()
                    if transcript_chunk:
                        logger.info(f"[Deepgram Live Transcription] Chunk: '{transcript_chunk}' (is_final: {is_final})")
                        
                        await manager.broadcast({
                            "type": "transcript_chunk",
                            "text": transcript_chunk,
                            "is_final": is_final
                        })
                        
                        if is_final:
                            # Append to our local cumulative buffer
                            transcript_buffer.append(transcript_chunk)
                            full_transcript = " ".join(transcript_buffer).strip()
                            logger.info(f"[Deepgram Utterance Complete] Cumulative Transcript: '{full_transcript}'")
                            
                            # Fire-and-forget Gemini analysis call
                            asyncio.create_task(run_background_gemini_analysis(full_transcript))
    except asyncio.CancelledError:
        logger.info("Deepgram receiver task cancelled.")
    except Exception as e:
        logger.error(f"Error in Deepgram receive loop: {e}")


@app.websocket("/api/v1/voice/stream")
async def voice_stream(websocket: WebSocket):
    """
    Stateful WebSocket endpoint to accept live raw audio streams from Twilio Media Streams.
    Decodes mulaw packets and bridges them to the Deepgram Streaming API.
    Runs real-time scam evaluations in the background when utterances are completed.
    """
    # Accept the incoming Twilio connection
    await websocket.accept()
    logger.info("Accepted Twilio Voice Stream WebSocket connection.")

    # Enforce Deepgram credential validation
    if not settings.deepgram_api_key:
        logger.error("DEEPGRAM_API_KEY is not configured! Closing websocket.")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="DEEPGRAM_API_KEY is missing")
        return

    # Deepgram WebSocket URL with configuration for Twilio's raw 8kHz mulaw encoding
    deepgram_url = (
        "wss://api.deepgram.com/v1/listen?"
        "model=flux-general-multi&"
        "smart_format=true&"
        "interim_results=true&"
        "encoding=mulaw&"
        "sample_rate=8000&"
        "channels=1"
    )

    headers = {
        "Authorization": f"Token {settings.deepgram_api_key}"
    }

    # Dynamic inspection of websockets.connect parameter naming to support old and new versions
    import inspect
    connect_kwargs = {}
    sig = inspect.signature(websockets.connect)
    if "additional_headers" in sig.parameters:
        connect_kwargs["additional_headers"] = headers
    else:
        connect_kwargs["extra_headers"] = headers

    try:
        # Establish outbound connection to Deepgram Streaming API
        async with websockets.connect(deepgram_url, **connect_kwargs) as dg_ws:
            logger.info("Connected to Deepgram Streaming API successfully.")
            
            # Start background task to receive speech results
            receiver_task = asyncio.create_task(receive_from_deepgram(dg_ws))
            
            try:
                # Main Loop: Receive packets from Twilio, decode base64, send binary to Deepgram
                while True:
                    try:
                        message_text = await websocket.receive_text()
                    except Exception as e:
                        logger.info(f"Twilio client connection closed: {e}")
                        break
                        
                    data = json.loads(message_text)
                    event = data.get("event")
                    
                    if event == "media":
                        media = data.get("media", {})
                        payload = media.get("payload")
                        if payload:
                            # Decode incoming Twilio mulaw base64 audio block
                            audio_bytes = base64.b64decode(payload)
                            
                            # Pipe raw binary frame directly to Deepgram Streaming API
                            await dg_ws.send(audio_bytes)
                            
                    elif event == "stop":
                        logger.info("Twilio Stream sent stop event. Closing pipeline.")
                        break
                        
                    elif event == "start":
                        stream_sid = data.get("start", {}).get("streamSid")
                        logger.info(f"Twilio Media Stream started. Stream SID: {stream_sid}")
                        await manager.broadcast({
                            "type": "call_started",
                            "stream_sid": stream_sid
                        })
                        
            finally:
                # Clean up receiver task when loop terminates
                receiver_task.cancel()
                try:
                    await receiver_task
                except asyncio.CancelledError:
                    pass
                    
    except Exception as e:
        logger.error(f"Error in Voice Stream Pipeline: {e}")
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
        logger.info("Twilio Voice Stream WebSocket pipeline closed.")
        await manager.broadcast({
            "type": "call_stopped"
        })


@app.websocket("/api/v1/voice/stream/json")
async def voice_stream_json(websocket: WebSocket):
    """
    Alternative stateful WebSocket endpoint to accept raw JSON transcripts for call simulations.
    Expects messages of type: {"type": "transcript", "text": "..."}
    Broadcasts the state changes directly to the dashboard client.
    """
    await websocket.accept()
    logger.info("📞 Live call simulation connection established (JSON).")
    
    # Broadcast start of call
    await manager.broadcast({
        "type": "call_started",
        "stream_sid": "JSON_Sim_Stream"
    })
    
    conversation_buffer = []
    
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            
            if payload.get("type") == "transcript":
                new_text = payload.get("text")
                if new_text:
                    conversation_buffer.append(new_text)
                    full_transcript = " ".join(conversation_buffer).strip()
                    logger.info(f"🎙️ Updated Transcript Buffer: {full_transcript}")
                    
                    # Broadcast transcript chunk to update the live UI view
                    await manager.broadcast({
                        "type": "transcript_chunk",
                        "text": new_text,
                        "is_final": True
                    })
                    
                    # Run the transcript through our resilient live AI engine
                    try:
                        ai_analysis = await analyze_transcript(full_transcript)
                        # Broadcast the scam evaluation results
                        await manager.broadcast({
                            "type": "scam_evaluation",
                            "analysis": ai_analysis.model_dump()
                        })
                    except Exception as ai_err:
                        logger.error(f"Failed to analyze simulated call transcript: {ai_err}")
                        
    except WebSocketDisconnect:
        logger.info("📞 Simulated call disconnected. Cleaning up stream buffers.")
    finally:
        # Broadcast call disconnect
        await manager.broadcast({
            "type": "call_stopped"
        })
        try:
            await websocket.close()
        except Exception:
            pass


