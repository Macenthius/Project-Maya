import { useState, useRef, useEffect } from 'react'
import './index.css'

/**
 * App.tsx — Maya frontend entry point.
 *
 * Audio Architecture (Phase 4A fix):
 *   getUserMedia (browser mic) → AudioContext @ 16kHz → AudioWorklet (mic-processor.js)
 *   → onmessage(Float32Array chunk) → WebSocket.send(binary ArrayBuffer) → FastAPI /ws
 *
 * The backend receives raw binary audio bytes, NOT the server's physical microphone.
 * This makes the app deployable to any cloud environment.
 *
 * WebSocket message protocol:
 *   SEND:    binary ArrayBuffer  — 512-sample Float32 PCM chunk from mic
 *   RECEIVE: text JSON           — { type: "viz", vol: number }
 *                                  { type: "status", msg: string }
 *                                  { type: "error", msg: string }
 */

// WS URL from Vite env variable. Falls back to localhost for local dev.
// Set VITE_WS_URL in maya_ui/.env for other environments.
const WS_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws'

function App() {
  // --- Refs (don't cause re-renders, safe to use in callbacks/closures) ---
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const workletNodeRef = useRef<AudioWorkletNode | null>(null)
  const micStreamRef = useRef<MediaStream | null>(null)
  // statusRef mirrors the status state — needed so WS closure callbacks
  // read the current status rather than a stale closure-captured value.
  const statusRef = useRef('Ready')

  // --- State (drives UI re-renders) ---
  const [isActive, setIsActive] = useState(false)
  const [status, setStatus] = useState('Ready')
  const [volume, setVolume] = useState(0.0)
  const [micError, setMicError] = useState<string | null>(null)

  // Keep statusRef in sync with status state on every render
  useEffect(() => {
    statusRef.current = status
  }, [status])

  // Cleanup WebSocket and AudioContext on component unmount
  useEffect(() => {
    return () => { cleanupSession() }
  }, [])

  // -------------------------------------------------------------------------
  // Session teardown — stops mic, closes AudioContext, closes WebSocket.
  // Always call this before starting a new session.
  // -------------------------------------------------------------------------
  const cleanupSession = () => {
    // 1. Cancel any pending reconnect timer
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }

    // 2. Disconnect and destroy the AudioWorklet node
    if (workletNodeRef.current) {
      workletNodeRef.current.disconnect()
      workletNodeRef.current = null
    }

    // 3. Stop all microphone media tracks (releases OS-level mic lock)
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach(track => track.stop())
      micStreamRef.current = null
    }

    // 4. Close and destroy the AudioContext
    if (audioContextRef.current) {
      audioContextRef.current.close()
      audioContextRef.current = null
    }

    // 5. Close the WebSocket, suppressing its onclose handler so it
    //    doesn't trigger an unintended auto-reconnect loop
    if (wsRef.current) {
      wsRef.current.onclose = null
      wsRef.current.onerror = null
      wsRef.current.close()
      wsRef.current = null
    }
  }

  // -------------------------------------------------------------------------
  // startMicCapture — requests mic permission, creates a 16kHz AudioContext,
  // loads the AudioWorklet module, and wires up the mic source → worklet node.
  // Returns the AudioWorkletNode or throws on permission denied / load failure.
  // -------------------------------------------------------------------------
  const startMicCapture = async (ws: WebSocket) => {
    // Request mic access — this is what actually triggers the browser prompt
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: 16000,        // Target 16kHz; actual rate depends on hardware
        channelCount: 1,          // Mono — VAD and Whisper only need mono
        echoCancellation: true,   // Suppress Maya's own speaker output from re-entering the mic
        noiseSuppression: true,
        autoGainControl: true,
      }
    })
    micStreamRef.current = stream

    // Create AudioContext at 16kHz. If the hardware doesn't support exactly
    // 16kHz, the browser resamples it internally.
    const audioContext = new AudioContext({ sampleRate: 16000 })
    audioContextRef.current = audioContext

    // Load the AudioWorklet processor module from /public/mic-processor.js
    await audioContext.audioWorklet.addModule('/mic-processor.js')

    // Create the worklet node and connect it to the audio graph
    const workletNode = new AudioWorkletNode(audioContext, 'mic-processor')
    workletNodeRef.current = workletNode

    // Wire: mic MediaStream source → worklet node → (no destination = no speaker output)
    const micSource = audioContext.createMediaStreamSource(stream)
    micSource.connect(workletNode)
    // We do NOT connect workletNode to audioContext.destination — we don't want
    // to route the raw mic back to speakers (that would cause echo feedback).

    // Each time the worklet posts a 512-sample chunk, send it as binary over WS
    workletNode.port.onmessage = (event: MessageEvent<Float32Array>) => {
      if (ws.readyState === WebSocket.OPEN) {
        // Send the underlying ArrayBuffer — zero extra allocation
        ws.send(event.data.buffer)
      }
    }
  }

  // -------------------------------------------------------------------------
  // connectWebSocket — opens the WS, wires up handlers, and on open kicks off
  // microphone capture. This is a full async flow.
  // -------------------------------------------------------------------------
  const connectWebSocket = async () => {
    if (
      wsRef.current &&
      (wsRef.current.readyState === WebSocket.OPEN ||
        wsRef.current.readyState === WebSocket.CONNECTING)
    ) {
      return
    }

    setStatus('Connecting...')
    setMicError(null)

    const ws = new WebSocket(WS_URL)
    // We receive binary audio data (in future) as ArrayBuffers, not Blobs
    ws.binaryType = 'arraybuffer'

    ws.onopen = async () => {
      console.info('[Maya] WebSocket connected')
      try {
        await startMicCapture(ws)
        setStatus('Listening...')
        setIsActive(true)
        if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current)
      } catch (err) {
        // Mic permission denied or hardware error
        const msg = err instanceof Error ? err.message : 'Microphone access denied'
        console.error('[Maya] Mic error:', msg)
        setMicError(msg)
        setStatus('Ready')
        setIsActive(false)
        ws.close()
      }
    }

    ws.onmessage = (event) => {
      // We only expect text JSON from the server (viz/status/error frames)
      if (typeof event.data === 'string') {
        try {
          const data = JSON.parse(event.data)
          if (data.type === 'viz') {
            // Scale volume to [0, 2] for visual feedback
            setVolume(Math.min(data.vol * 5, 2.0))
          } else if (data.type === 'status') {
            setStatus(data.msg)
          } else if (data.type === 'error') {
            console.error('[Maya] Server error:', data.msg)
            setStatus(`Error: ${data.msg}`)
          }
        } catch {
          console.warn('[Maya] Malformed WS message')
        }
      }
    }

    ws.onerror = (e) => {
      console.error('[Maya] WebSocket error:', e)
      setStatus('Connection Error')
      setIsActive(false)
    }

    ws.onclose = (event) => {
      console.info('[Maya] WebSocket closed, code:', event.code)
      setIsActive(false)
      // Auto-reconnect only when the close was not user-initiated.
      // We check statusRef (not status) to avoid stale closure capture.
      if (statusRef.current !== 'Ready' && statusRef.current !== 'Deactivating...') {
        setStatus('Reconnecting...')
        reconnectTimerRef.current = setTimeout(() => connectWebSocket(), 3000)
      }
    }

    wsRef.current = ws
  }

  // -------------------------------------------------------------------------
  // toggleSession — the single user action. Starts or stops the session.
  // -------------------------------------------------------------------------
  const toggleSession = () => {
    if (isActive) {
      setStatus('Deactivating...')
      cleanupSession()
      setIsActive(false)
      setVolume(0)
      setStatus('Ready')
    } else {
      connectWebSocket()
    }
  }

  // -------------------------------------------------------------------------
  // Render
  // -------------------------------------------------------------------------
  const isListening = isActive && volume > 0.1

  return (
    <div className="min-h-screen flex items-center justify-center p-6 bg-background">

      {/* ---- Main Call Card ---- */}
      <div
        id="maya-call-card"
        onClick={!micError ? toggleSession : undefined}
        className={[
          'w-full max-w-sm aspect-square sesame-panel rounded-[2rem]',
          'flex flex-col items-center justify-center',
          'border-[1.5px] border-border shadow-sm',
          'transition-all duration-200 select-none',
          !micError ? 'cursor-pointer active:scale-95' : 'cursor-default opacity-60',
          isActive ? 'bg-primary' : '',
        ].join(' ')}
      >
        {/* Phone icon + name */}
        <div className="flex items-center gap-4 text-3xl font-semibold text-foreground tracking-tight">
          <svg
            xmlns="http://www.w3.org/2000/svg"
            viewBox="0 0 24 24"
            fill="currentColor"
            className={`w-8 h-8 transition-all duration-300 ${isListening ? 'animate-pulse text-green-700' : 'text-foreground/70'}`}
          >
            <path
              fillRule="evenodd"
              d="M1.5 4.5a3 3 0 013-3h1.372c.86 0 1.61.586 1.819 1.42l1.105 4.423a1.875 1.875 0 01-.694 1.955l-1.293.97c-.135.101-.164.249-.126.352a11.285 11.285 0 006.697 6.697c.103.038.25.009.352-.126l.97-1.293a1.875 1.875 0 011.955-.694l4.423 1.105c.834.209 1.42.959 1.42 1.82V19.5a3 3 0 01-3 3h-2.25C8.552 22.5 1.5 15.448 1.5 6.75V4.5z"
              clipRule="evenodd"
            />
          </svg>
          Maya
        </div>

        {/* Status text */}
        <div className="mt-6 text-sm font-medium opacity-60">
          {micError
            ? '🎙️ Mic access required'
            : isActive
              ? (isListening ? 'Listening...' : status)
              : 'Tap to connect'
          }
        </div>
      </div>

      {/* ---- Mic error detail (below card) ---- */}
      {micError && (
        <p className="absolute bottom-8 text-xs text-red-600 opacity-70 text-center px-6">
          {micError}. Please allow microphone access in your browser and try again.
        </p>
      )}
    </div>
  )
}

export default App
