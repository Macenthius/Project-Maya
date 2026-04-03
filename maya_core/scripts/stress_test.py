import asyncio
import websockets
import json
import numpy as np

async def talk(client_id: int):
    # Connect
    uri = "ws://localhost:8000/ws"
    async with websockets.connect(uri) as ws:
        print(f"[Client {client_id}] connected.")
        
        # Send enough dummy noise chunks to trigger a VAD 'start'
        noise_chunk = np.random.normal(0, 0.5, size=512).astype(np.float32).tobytes()
        for i in range(10): 
            await ws.send(noise_chunk)
            await asyncio.sleep(0.02)
        
        print(f"[Client {client_id}] finished speaking. Awaiting inference...")
        
        # Simulate silence to trigger VAD 'end'
        silence_chunk = np.zeros(512, dtype=np.float32).tobytes()
        for i in range(15):
            await ws.send(silence_chunk)
            await asyncio.sleep(0.02)
            
        # We expect a status that the bot is thinking/busy 
        while True:
            response = await ws.recv()
            if isinstance(response, str):
                msg = json.loads(response)
                print(f"[Client {client_id} status] {msg}")
                if msg.get("type") == "status" and msg.get("msg") in ["Maya is busy, please wait...", "Listening..."]:
                    break
        print(f"[Client {client_id}] complete.")

async def main():
    print("Testing concurrency lock on Maya backend...")
    # Fire two clients exactly at the same time
    await asyncio.gather(
        talk(1),
        talk(2) 
    )

if __name__ == "__main__":
    asyncio.run(main())
