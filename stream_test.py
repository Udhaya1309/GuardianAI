import asyncio
import websockets
import json

async def simulate_voice_call():
    # Connect directly to your local FastAPI voice socket (JSON simulator route)
    uri = "ws://127.0.0.1:8000/api/v1/voice/stream/json"
    
    async with websockets.connect(uri) as websocket:
        print("[SUCCESS] Connected to GuardianAI Voice Stream pipeline.")
        print("Sending conversation logs step-by-step...\n")
        
        # A classic, evolving social engineering phone script
        conversation_script = [
            "Hello? Yes, this is John speaking. Who is this?",
            "Hi John, I am calling from the Fraud Prevention Department at your main banking institution.",
            "Oh, is there a problem with my account?",
            "Yes, we detected a suspicious charge of $1,200 originating from an overseas terminal.",
            "To secure your funds immediately, I need you to confirm your identity by reading back the 6-digit verification code we just texted to your mobile device.",
            "Wait, why do you need my one-time password code over the phone?",
            "If you do not provide the code right now, we will be forced to freeze all active accounts and legal action may be taken."
        ]
        
        for turn in conversation_script:
            # Mimic natural conversation pauses (3 seconds per sentence exchange)
            await asyncio.sleep(3)
            
            payload = {
                "type": "transcript",
                "text": turn
            }
            
            await websocket.send(json.dumps(payload))
            print(f"-> Sent Call Sentence: '{turn}'")
            
        print("\n[FINISHED] Simulated call ended.")

if __name__ == "__main__":
    asyncio.run(simulate_voice_call())
