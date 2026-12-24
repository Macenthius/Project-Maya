import { useState, useRef, useEffect } from 'react'
import './index.css'

/**
 * App.tsx — Maya frontend (Phase 11: Sesame-style call UI)
 *
 * Audio Architecture:
 *   getUserMedia (browser mic) → AudioContext @ 16kHz → AudioWorklet (mic-processor.js)
 *   → onmessage(Float32Array chunk) → WebSocket.send(binary ArrayBuffer) → FastAPI /ws
 *
 * WebSocket message protocol:
 *   SEND binary:  ArrayBuffer     — 512-sample Float32 PCM chunk from mic
 *   RECEIVE: { type: "viz",        vol: number }
 *            { type: "status",     msg: string }
 *            { type: "transcript", role: "user"|"maya", text: string, merge?: boolean }
 *              merge=true (user only): the text includes the previous user
 *              message, which Maya never answered (the user only paused) —
 *              replace that message instead of adding a new one.
 *            { type: "error",      msg: string }
 */

const WS_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws'

// ---------------------------------------------------------------------------
// Greetings — one is picked at random when the page loads.
// ---------------------------------------------------------------------------
const GREETINGS = [
  "Hey there! Tap the orb whenever you're ready.",
  "Hello! I'm here whenever you feel like talking.",
  "Hi! Take your time — tap to start when you're ready.",
  "Good to see you. I'm here whenever you need me.",
  "Hey! I'm Maya. Tap the orb to begin.",
  "Hello there. Whenever you're ready, just tap.",
  "Hi there! I'm listening whenever you want to begin.",
  "Good to have you here. Tap when you're ready to chat.",
]

function pickGreeting(): string {
  return GREETINGS[Math.floor(Math.random() * GREETINGS.length)]
}

interface Message {
  id: number
  role: 'user' | 'maya'
  text: string
}

/**
 * Play a brief, soft chime using Web Audio API.
 * Called when Maya finishes speaking (Speaking → Listening transition).
 */
function playEndChime(): void {
  try {
    const ctx = new AudioContext()
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.type = 'sine'
    osc.frequency.value = 528
    gain.gain.setValueAtTime(0.06, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.65)
    osc.start(ctx.currentTime)
    osc.stop(ctx.currentTime + 0.65)
    setTimeout(() => void ctx.close(), 1000)
  } catch {
    // Web Audio unavailable — fail silently
  }
}

function App() {
  // --- Refs ---
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const workletNodeRef = useRef<AudioWorkletNode | null>(null)
  const micStreamRef = useRef<MediaStream | null>(null)
  const statusRef = useRef('Ready')
  const messageIdRef = useRef(0)
  const prevStatusRef = useRef('Ready')
  const isMutedRef = useRef(false)

  // --- State ---
  const [isActive, setIsActive] = useState(false)
  const [status, setStatus] = useState('Ready')
  const [volume, setVolume] = useState(0.0)
  const [micError, setMicError] = useState<string | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [isMuted, setIsMuted] = useState(false)
  const [greeting] = useState(pickGreeting)

  // Keep refs in sync
  useEffect(() => { statusRef.current = status }, [status])
  useEffect(() => { isMutedRef.current = isMuted }, [isMuted])

  // End-of-response chime: Speaking → Listening
  useEffect(() => {
    if (prevStatusRef.current === 'Speaking...' && status === 'Listening...') {
      playEndChime()
    }
    prevStatusRef.current = status
  }, [status])

  // Cleanup on unmount
  useEffect(() => {
    return () => { cleanupSession() }
  }, [])

  // ---------------------------------------------------------------------------
  // Derived state
  // ---------------------------------------------------------------------------
  const isMayaSpeaking = status === 'Speaking...'
  const isThinking = (
    status === 'Thinking...' ||
    status === 'Transcribing...' ||
    status === 'Understanding...' ||
    status === 'Loading...' ||
    status === 'Waking up...'
  )
  // User is interrupting: speaking while Maya is speaking
  const userInterrupting = isMayaSpeaking && volume > 0.15

  // Volume-driven scale: orb reacts to mic input (user) or TTS volume (maya)
  // For user speech: vol 0–2.0 → scale 1.0–1.12
  // For maya speech: orb pulses on its own animation, no scale needed
  const orbVolumeScale = isActive && !isMayaSpeaking && volume > 0.05
    ? 1.0 + Math.min(volume * 0.06, 0.12)
    : 1.0

  type OrbState = 'idle' | 'listening' | 'thinking' | 'speaking'
  let orbState: OrbState = 'idle'
  if (!isActive) orbState = 'idle'
  else if (userInterrupting) orbState = 'listening'
  else if (isMayaSpeaking) orbState = 'speaking'
  else if (isThinking) orbState = 'thinking'
  else orbState = 'listening'

  // ---------------------------------------------------------------------------
  // Session teardown
  // ---------------------------------------------------------------------------
  const cleanupSession = () => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
    if (workletNodeRef.current) {
      workletNodeRef.current.disconnect()
      workletNodeRef.current = null
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach(t => t.stop())
      micStreamRef.current = null
    }
    if (audioContextRef.current) {
      audioContextRef.current.close()
      audioContextRef.current = null
    }
    if (wsRef.current) {
      wsRef.current.onclose = null
      wsRef.current.onerror = null
      wsRef.current.close()
      wsRef.current = null
    }
  }

  // ---------------------------------------------------------------------------
  // Mute toggle — silences mic chunks sent to backend
  // ---------------------------------------------------------------------------
  const toggleMute = () => {
    setIsMuted(prev => {
      isMutedRef.current = !prev
      return !prev
    })
  }

  // ---------------------------------------------------------------------------
  // Mic capture
  // ---------------------------------------------------------------------------
  const startMicCapture = async (ws: WebSocket) => {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: 16000,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      }
    })
    micStreamRef.current = stream

    const audioContext = new AudioContext({ sampleRate: 16000 })
    audioContextRef.current = audioContext

    await audioContext.audioWorklet.addModule('/mic-processor.js')

    const workletNode = new AudioWorkletNode(audioContext, 'mic-processor')
    workletNodeRef.current = workletNode

    const micSource = audioContext.createMediaStreamSource(stream)
    micSource.connect(workletNode)

    workletNode.port.onmessage = (event: MessageEvent<Float32Array>) => {
      // Always send audio — even when Maya is speaking — so VAD can detect
      // interrupts. While muted, send silence of the same length instead of
      // nothing: the server's VAD needs ~300 ms of silence to end a turn, so
      // stopping the stream mid-turn left it waiting until the user unmuted
      // and made a sound.
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(isMutedRef.current ? new Float32Array(event.data.length).buffer : event.data.buffer)
      }
    }
  }

  // ---------------------------------------------------------------------------
  // WebSocket connection
  // ---------------------------------------------------------------------------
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
    ws.binaryType = 'arraybuffer'

    ws.onopen = async () => {
      console.info('[Maya] WebSocket connected')
      try {
        await startMicCapture(ws)
        setStatus('Listening...')
        setIsActive(true)
        if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current)
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Microphone access denied'
        console.error('[Maya] Mic error:', msg)
        setMicError(msg)
        setStatus('Ready')
        setIsActive(false)
        ws.close()
      }
    }

    ws.onmessage = (event) => {
      if (typeof event.data === 'string') {
        try {
          const data = JSON.parse(event.data)
          if (data.type === 'viz') {
            setVolume(Math.min(data.vol * 5, 2.0))
          } else if (data.type === 'status') {
            setStatus(data.msg)
          } else if (data.type === 'transcript') {
            const role = data.role as 'user' | 'maya'
            const text = data.text as string
            setMessages(prev => {
              // Merged utterance: replace the last user message if Maya has not
              // answered it (it is still the last message in the list).
              const last = prev[prev.length - 1]
              if (role === 'user' && data.merge === true && last?.role === 'user') {
                return [...prev.slice(0, -1), { ...last, text }]
              }
              return [...prev, { id: ++messageIdRef.current, role, text }]
            })
          } else if (data.type === 'error') {
            console.error('[Maya] Server error:', data.msg)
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
      if (statusRef.current !== 'Ready' && statusRef.current !== 'Deactivating...') {
        setStatus('Reconnecting...')
        reconnectTimerRef.current = setTimeout(() => connectWebSocket(), 3000)
      }
    }

    wsRef.current = ws
  }

  // ---------------------------------------------------------------------------
  // Start / end call
  // ---------------------------------------------------------------------------
  const startCall = () => {
    if (isActive || micError) return
    setMessages([])
    setIsMuted(false)
    connectWebSocket()
  }

  const endCall = () => {
    setStatus('Deactivating...')
    cleanupSession()
    setIsActive(false)
    setVolume(0)
    setStatus('Ready')
    setIsMuted(false)
  }

  // ---------------------------------------------------------------------------
  // Status label
  // ---------------------------------------------------------------------------
  const statusLabel = (() => {
    if (micError) return 'mic access required'
    if (!isActive) return ''   // greeting handles pre-call text
    const s = status.toLowerCase()
    if (s.includes('listening')) return 'listening'
    if (s.includes('transcrib') || s.includes('understand')) return 'understanding...'
    if (s.includes('thinking')) return 'thinking...'
    if (s.includes('loading') || s.includes('waking')) return 'waking up...'
    if (s.includes('speaking')) return 'speaking...'
    if (s.includes('reconnect')) return 'reconnecting...'
    if (s.includes('connect')) return 'connecting...'
    return s
  })()

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------
  return (
    // Three rows: spacer | orb + controls | transcript. The transcript has its own
    // row, so a long reply can no longer grow up over the mute and end-call buttons.
    <div className="fixed inset-0 grid grid-rows-[minmax(0,1fr)_auto_minmax(0,1fr)] justify-items-center bg-background overflow-hidden px-6">

      {/* ---- Pre-call greeting ---- */}
      {!isActive && !micError && (
        <div className="absolute top-[26vh] flex flex-col items-center gap-2">
          <p className="greeting-text">{greeting}</p>
        </div>
      )}

      {/* Row 1: spacer that keeps the orb centred */}
      <div aria-hidden="true" />

      {/* ---- Row 2: orb area and call controls ---- */}
      <div className="flex flex-col items-center">
      <div className="flex flex-col items-center gap-5 flex-shrink-0">

        {/* Orb */}
        <div
          className={`relative flex items-center justify-center ${!isActive && !micError ? 'cursor-pointer' : ''}`}
          onClick={!isActive && !micError ? startCall : undefined}
          role={!isActive ? 'button' : undefined}
          aria-label={!isActive ? 'Start call with Maya' : undefined}
        >
          {/* Volume ripple rings — user speaking or Maya speaking */}
          {isActive && volume > 0.08 && (
            <>
              <div
                className="absolute rounded-full orb-ring animate-vol-ring"
                style={{
                  width: `${160 + Math.min(volume * 40, 60)}px`,
                  height: `${160 + Math.min(volume * 40, 60)}px`,
                  opacity: Math.min(volume * 0.5, 0.45),
                }}
              />
              <div
                className="absolute rounded-full orb-ring animate-vol-ring"
                style={{
                  width: `${160 + Math.min(volume * 65, 90)}px`,
                  height: `${160 + Math.min(volume * 65, 90)}px`,
                  opacity: Math.min(volume * 0.3, 0.25),
                  animationDelay: '0.25s',
                }}
              />
            </>
          )}

          {/* Interrupt ring */}
          {userInterrupting && (
            <div className="absolute w-[210px] h-[210px] rounded-full orb-ring-interrupt animate-interrupt-ring" />
          )}

          <div
            className={`orb orb-${orbState}`}
            style={{ transform: `scale(${orbVolumeScale})` }}
          />
        </div>

        {/* Name */}
        <h1 className="text-xl font-light tracking-[0.35em] text-foreground/60 select-none">
          maya
        </h1>

        {/* Status label — only shown during active call */}
        {isActive && (
          <p className="text-[0.62rem] font-medium tracking-[0.18em] uppercase text-foreground/35 select-none h-4 transition-opacity duration-500">
            {statusLabel}
          </p>
        )}

      </div>

      {/* ---- Call controls — shown only during active call ---- */}
      {isActive && (
        <div className="call-controls">
          <button
            onClick={toggleMute}
            className={`call-btn call-btn-mute ${isMuted ? 'call-btn-muted' : ''}`}
            aria-label={isMuted ? 'Unmute' : 'Mute'}
            title={isMuted ? 'Unmute' : 'Mute'}
          >
            {isMuted ? (
              // Muted mic icon
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="1" y1="1" x2="23" y2="23"/>
                <path d="M9 9v3a3 3 0 0 0 5.12 2.12M15 9.34V4a3 3 0 0 0-5.94-.6"/>
                <path d="M17 16.95A7 7 0 0 1 5 12v-2m14 0v2a7 7 0 0 1-.11 1.23"/>
                <line x1="12" y1="19" x2="12" y2="23"/>
                <line x1="8" y1="23" x2="16" y2="23"/>
              </svg>
            ) : (
              // Active mic icon
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
                <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
                <line x1="12" y1="19" x2="12" y2="23"/>
                <line x1="8" y1="23" x2="16" y2="23"/>
              </svg>
            )}
          </button>

          <button
            onClick={endCall}
            className="call-btn call-btn-end"
            aria-label="End call"
            title="End call"
          >
            {/* Phone hang-up icon */}
            <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
              <path d="M6.6 10.8c1.4 2.8 3.8 5.1 6.6 6.6l2.2-2.2c.3-.3.7-.4 1-.2 1.1.4 2.3.6 3.6.6.6 0 1 .4 1 1V20c0 .6-.4 1-1 1-9.4 0-17-7.6-17-17 0-.6.4-1 1-1h3.5c.6 0 1 .4 1 1 0 1.3.2 2.5.6 3.6.1.3 0 .7-.2 1L6.6 10.8z"/>
            </svg>
          </button>
        </div>
      )}
      </div>

      {/* ---- Row 3: transcript — fixed frame, no scrolling ---- */}
      {/* Shows at most 2 most-recent messages, latest at the bottom. If they don't
          fit the row, the top is clipped under a fade, so the latest stays readable. */}
      {!(isActive && messages.length > 0) && <div aria-hidden="true" />}
      {isActive && messages.length > 0 && (() => {
        const visible = messages.slice(-2)
        const isLatest = (id: number) => id === visible[visible.length - 1].id
        return (
          <div className="transcript-frame">
            {visible.map((msg, i) => {
              const fade = !isLatest(msg.id)
              return (
                <div
                  key={msg.id}
                  className={`transcript-msg ${fade ? 'transcript-msg-fading' : 'animate-message-in'} ${
                    msg.role === 'user' ? 'items-end' : 'items-start'
                  }`}
                  style={{ zIndex: i + 1 }}
                >
                  <span className="transcript-label">
                    {msg.role === 'user' ? 'you' : 'maya'}
                  </span>
                  <p className={`transcript-text ${msg.role === 'user' ? 'text-right' : 'text-left'}`}>
                    {!fade
                      ? msg.text.split(' ').map((word, wi) => (
                          <span
                            key={wi}
                            className="inline word-reveal"
                            style={{ animationDelay: `${Math.min(wi * 28, 1400)}ms` }}
                          >
                            {word}{' '}
                          </span>
                        ))
                      : msg.text
                    }
                  </p>
                </div>
              )
            })}
          </div>
        )
      })()}

      {/* ---- Mic error ---- */}
      {micError && (
        <p className="fixed bottom-8 left-0 right-0 text-xs text-red-600/55 text-center px-8">
          {micError}. Allow microphone access in your browser and try again.
        </p>
      )}

    </div>
  )
}

export default App
