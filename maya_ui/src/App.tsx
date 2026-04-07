import { useState, useRef, useEffect } from 'react'
import './index.css'

/**
 * App.tsx — Maya frontend entry point (Phase 10: Conversation intelligence).
 *
 * Audio Architecture:
 *   getUserMedia (browser mic) → AudioContext @ 16kHz → AudioWorklet (mic-processor.js)
 *   → onmessage(Float32Array chunk) → WebSocket.send(binary ArrayBuffer) → FastAPI /ws
 *
 * WebSocket message protocol:
 *   SEND binary:  ArrayBuffer     — 512-sample Float32 PCM chunk from mic
 *   SEND text:    {"type": "control", "action": "set_voice", "voice": "af_bella"}
 *   RECEIVE: { type: "viz",        vol: number }
 *            { type: "status",     msg: string }
 *            { type: "transcript", role: "user"|"maya", text: string }
 *            { type: "error",      msg: string }
 *
 * Phase 9 additions (recap):
 *   - Interrupt visual, word reveal, end-of-response chime, push-to-talk.
 *
 * Phase 10 additions:
 *   - Voice persona selector: UI cycles through 4 Kokoro voices; sends set_voice control frame.
 *   - Mood indicator: keyword-based affect detection on recent user messages; ambient label.
 *   - Session recap: duration + exchange count card shown when session ends.
 */

const WS_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws'

// ---------------------------------------------------------------------------
// Voice personas — must match settings.tts.available_voices on the backend.
// All are valid Kokoro-onnx v1.0 presets; no model reload required.
// ---------------------------------------------------------------------------
const VOICE_OPTIONS: { id: string; label: string }[] = [
  { id: 'af_bella', label: 'Bella' },
  { id: 'af_sarah', label: 'Sarah' },
  { id: 'am_adam',  label: 'Adam'  },
  { id: 'bf_emma',  label: 'Emma'  },
]

// ---------------------------------------------------------------------------
// Mood detection — keyword-based affect classifier.
// Categories derived from common therapeutic conversation patterns.
// ---------------------------------------------------------------------------
const MOOD_KEYWORDS: Record<string, string[]> = {
  anxious:    ['anxious', 'anxiety', 'worry', 'worried', 'stress', 'stressed', 'nervous', 'panic', 'scared', 'overwhelm'],
  sad:        ['sad', 'cry', 'crying', 'lonely', 'depressed', 'depression', 'hopeless', 'empty', 'hurt', 'lost', 'miss', 'missing'],
  frustrated: ['frustrated', 'frustration', 'angry', 'anger', 'upset', 'annoyed', 'stuck', 'useless'],
  hopeful:    ['hope', 'hopeful', 'better', 'improving', 'grateful', 'thankful', 'happy', 'good', 'progress', 'proud'],
}

interface Message {
  id: number
  role: 'user' | 'maya'
  text: string
}

interface SessionRecap {
  durationMs: number
  exchangeCount: number  // number of maya turns (each is one exchange)
}

// Maps backend status strings to calm, human-readable UI labels.
function toStatusLabel(status: string, isActive: boolean, micError: string | null): string {
  if (micError) return 'mic access required'
  const s = status.toLowerCase()
  if (s === 'ready' || s === 'deactivating...') return 'tap to begin'
  if (s.includes('listening')) return 'listening'
  if (s.includes('transcrib')) return 'understanding...'
  if (s.includes('thinking')) return 'thinking...'
  if (s.includes('loading') || s.includes('waking')) return 'waking up...'
  if (s.includes('speaking')) return 'speaking...'
  if (s.includes('reconnect')) return 'reconnecting...'
  if (s.includes('busy')) return 'one moment...'
  if (s.includes('connect')) return isActive ? 'connected' : 'connecting...'
  if (s.includes('error')) return 'something went wrong'
  if (!isActive) return 'tap to begin'
  return s
}

/**
 * Detect the dominant emotional tone across the last 3 user messages.
 * Returns null if no strong signal is found (< 1 keyword match across categories).
 */
function detectMood(messages: Message[]): string | null {
  const recent = messages.filter(m => m.role === 'user').slice(-3)
  if (recent.length === 0) return null
  const text = recent.map(m => m.text.toLowerCase()).join(' ')

  let topMood: string | null = null
  let topCount = 0
  for (const [mood, keywords] of Object.entries(MOOD_KEYWORDS)) {
    const count = keywords.filter(kw => text.includes(kw)).length
    if (count > topCount) {
      topCount = count
      topMood = mood
    }
  }
  return topCount > 0 ? topMood : null
}

/** Format a millisecond duration as a human-readable string. */
function formatDuration(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000)
  if (totalSeconds < 60) return '< 1 min'
  const minutes = Math.round(ms / 60_000)
  return `${minutes} min`
}

/**
 * Play a brief, soft chime using Web Audio API. No external assets required.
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
    osc.frequency.value = 528  // Hz — pleasant mid-range tone
    gain.gain.setValueAtTime(0.06, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.65)
    osc.start(ctx.currentTime)
    osc.stop(ctx.currentTime + 0.65)
    // Close context after playback to avoid accumulating suspended contexts
    setTimeout(() => void ctx.close(), 1000)
  } catch {
    // Web Audio API unavailable (old browser) — fail silently
  }
}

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
  const transcriptEndRef = useRef<HTMLDivElement | null>(null)
  // Stable ID source for message keys — avoids index-based key instability
  const messageIdRef = useRef(0)
  // PTT refs — used inside worklet callbacks where state would be stale
  const isPTTModeRef = useRef(false)
  const pttHeldRef = useRef(false)
  // Previous status for chime transition detection
  const prevStatusRef = useRef('Ready')
  // Session start timestamp — used to compute session duration for recap
  const sessionStartRef = useRef<number | null>(null)

  // --- State (drives UI re-renders) ---
  const [isActive, setIsActive] = useState(false)
  const [status, setStatus] = useState('Ready')
  const [volume, setVolume] = useState(0.0)
  const [micError, setMicError] = useState<string | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [isPTTMode, setIsPTTMode] = useState(false)
  const [pttHeld, setPttHeld] = useState(false)
  // Phase 10 state
  const [activeVoice, setActiveVoice] = useState('af_bella')
  const [mood, setMood] = useState<string | null>(null)
  const [sessionRecap, setSessionRecap] = useState<SessionRecap | null>(null)

  // Keep statusRef in sync with status state on every render
  useEffect(() => { statusRef.current = status }, [status])

  // Keep isPTTModeRef in sync (worklet callback reads this without re-binding)
  useEffect(() => { isPTTModeRef.current = isPTTMode }, [isPTTMode])

  // Auto-scroll transcript to the latest message
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // End-of-response chime: play when status transitions Speaking → Listening.
  useEffect(() => {
    if (prevStatusRef.current === 'Speaking...' && status === 'Listening...') {
      playEndChime()
    }
    prevStatusRef.current = status
  }, [status])

  // Mood detection: re-classify on each new message.
  useEffect(() => {
    setMood(detectMood(messages))
  }, [messages])

  // Push-to-talk keyboard handlers — active only during a live session.
  useEffect(() => {
    if (!isActive) return

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space' && isPTTModeRef.current && !e.repeat) {
        e.preventDefault()
        pttHeldRef.current = true
        setPttHeld(true)
      }
    }
    const handleKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space' && isPTTModeRef.current) {
        e.preventDefault()
        pttHeldRef.current = false
        setPttHeld(false)
        setVolume(0)
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('keyup', handleKeyUp)
    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      window.removeEventListener('keyup', handleKeyUp)
    }
  }, [isActive])

  // Cleanup WebSocket and AudioContext on component unmount
  useEffect(() => {
    return () => { cleanupSession() }
  }, [])

  // --- Derived state ---
  const isMayaSpeaking = status === 'Speaking...'
  const isThinking = (
    status === 'Thinking...' ||
    status === 'Transcribing...' ||
    status === 'Loading...' ||
    status === 'Maya is busy, please wait...'
  )
  const isListening = isActive && !isThinking && !isMayaSpeaking

  // Interrupt detection: user is speaking while Maya is speaking.
  const userInterrupting = isMayaSpeaking && volume > 0.18

  // In PTT mode, pulse rings only show when spacebar is held.
  const userIsSpeaking = isListening && volume > 0.1 && (!isPTTMode || pttHeld)

  type OrbState = 'idle' | 'listening' | 'thinking' | 'speaking'
  let orbState: OrbState = 'idle'
  if (userInterrupting) orbState = 'listening'
  else if (isMayaSpeaking) orbState = 'speaking'
  else if (isThinking) orbState = 'thinking'
  else if (isListening) {
    orbState = (isPTTMode && !pttHeld) ? 'idle' : 'listening'
  }

  // -------------------------------------------------------------------------
  // Session teardown
  // -------------------------------------------------------------------------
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
      micStreamRef.current.getTracks().forEach(track => track.stop())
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
    pttHeldRef.current = false
    setPttHeld(false)
  }

  // -------------------------------------------------------------------------
  // Voice change — sends a set_voice control frame to the backend.
  // Voice takes effect on the next utterance (not mid-stream).
  // -------------------------------------------------------------------------
  const handleVoiceSelect = (voiceId: string) => {
    setActiveVoice(voiceId)
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({
        type: 'control',
        action: 'set_voice',
        voice: voiceId,
      }))
    }
  }

  // -------------------------------------------------------------------------
  // Mic capture
  // -------------------------------------------------------------------------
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
      const shouldSend = !isPTTModeRef.current || pttHeldRef.current
      if (ws.readyState === WebSocket.OPEN && shouldSend) {
        ws.send(event.data.buffer)
      }
    }
  }

  // -------------------------------------------------------------------------
  // WebSocket connection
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
            setMessages(prev => [
              ...prev,
              {
                id: ++messageIdRef.current,
                role: data.role as 'user' | 'maya',
                text: data.text as string,
              },
            ])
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
      if (statusRef.current !== 'Ready' && statusRef.current !== 'Deactivating...') {
        setStatus('Reconnecting...')
        reconnectTimerRef.current = setTimeout(() => connectWebSocket(), 3000)
      }
    }

    wsRef.current = ws
  }

  // -------------------------------------------------------------------------
  // Toggle session — start or stop.
  // On stop: compute recap before clearing messages, then reset all state.
  // On start: clear previous recap, record start time, open WS.
  // -------------------------------------------------------------------------
  const toggleSession = () => {
    if (isActive) {
      // Compute recap using current messages (captured at click time)
      const exchangeCount = messages.filter(m => m.role === 'maya').length
      const durationMs = sessionStartRef.current != null
        ? Date.now() - sessionStartRef.current
        : 0
      if (messages.length > 0) {
        setSessionRecap({ durationMs, exchangeCount })
      }

      setStatus('Deactivating...')
      cleanupSession()
      setIsActive(false)
      setVolume(0)
      setStatus('Ready')
      setMessages([])
      setIsPTTMode(false)
      setMood(null)
    } else {
      setSessionRecap(null)
      setMessages([])
      sessionStartRef.current = Date.now()
      connectWebSocket()
    }
  }

  // -------------------------------------------------------------------------
  // Render
  // -------------------------------------------------------------------------
  const statusLabel = toStatusLabel(status, isActive, micError)

  const displayLabel = isPTTMode && isActive
    ? (pttHeld ? 'speaking' : 'hold space to speak')
    : statusLabel

  return (
    <div className="min-h-screen flex flex-col items-center bg-background px-6 pb-20">

      {/* ---- Orb + Name + Status + Controls ---- */}
      <div className="flex flex-col items-center gap-5 pt-[15vh] sm:pt-[20vh] pb-12 flex-shrink-0">

        {/* Orb with optional pulse rings */}
        <div
          className={`relative flex items-center justify-center ${!micError ? 'cursor-pointer' : 'cursor-default opacity-50'}`}
          onClick={!micError ? toggleSession : undefined}
          role="button"
          aria-label={isActive ? 'End session' : 'Start session'}
        >
          {userIsSpeaking && (
            <>
              <div className="absolute w-[210px] h-[210px] rounded-full orb-ring animate-pulse-ring" />
              <div
                className="absolute w-[185px] h-[185px] rounded-full orb-ring animate-pulse-ring"
                style={{ animationDelay: '0.55s' }}
              />
            </>
          )}

          {userInterrupting && (
            <div className="absolute w-[200px] h-[200px] rounded-full orb-ring-interrupt animate-interrupt-ring" />
          )}

          <div className={`orb orb-${orbState}`} />
        </div>

        {/* Name */}
        <h1 className="text-xl font-light tracking-[0.35em] text-foreground/60 select-none">
          maya
        </h1>

        {/* Status label */}
        <p className="text-[0.62rem] font-medium tracking-[0.18em] uppercase text-foreground/35 select-none h-4 transition-opacity duration-500">
          {displayLabel}
        </p>

        {/* Mood indicator — shown when affect is detected after the first few exchanges */}
        {mood && isActive && messages.filter(m => m.role === 'user').length >= 2 && (
          <p className="mood-indicator" aria-live="polite">
            {mood}
          </p>
        )}

        {/* Push-to-talk toggle */}
        {isActive && (
          <button
            onClick={() => setIsPTTMode(prev => !prev)}
            className="text-[0.52rem] tracking-[0.14em] uppercase select-none transition-colors duration-300 ptt-toggle"
            data-active={isPTTMode}
            aria-label={isPTTMode ? 'Switch to voice activity detection' : 'Switch to push-to-talk mode'}
          >
            {isPTTMode ? '● push to talk' : '○ push to talk'}
          </button>
        )}

        {/* Voice selector — shown during active session */}
        {isActive && (
          <div className="flex gap-4 items-center" role="group" aria-label="Voice persona">
            {VOICE_OPTIONS.map(v => (
              <button
                key={v.id}
                onClick={() => handleVoiceSelect(v.id)}
                className="voice-btn"
                data-active={activeVoice === v.id}
                aria-label={`Use ${v.label} voice`}
                aria-pressed={activeVoice === v.id}
              >
                {v.label}
              </button>
            ))}
          </div>
        )}

      </div>

      {/* ---- Session recap card — shown after session ends if there were exchanges ---- */}
      {sessionRecap && !isActive && (
        <div className="w-full max-w-xs mx-auto mb-8 animate-message-in">
          <div className="session-recap">
            <button
              onClick={() => setSessionRecap(null)}
              className="session-recap-close"
              aria-label="Dismiss session recap"
            >
              ×
            </button>
            <p className="session-recap-stat">
              {formatDuration(sessionRecap.durationMs)}
              {' · '}
              {sessionRecap.exchangeCount} exchange{sessionRecap.exchangeCount !== 1 ? 's' : ''}
            </p>
          </div>
        </div>
      )}

      {/* ---- Transcript panel ---- */}
      {messages.length > 0 && (
        <div className="w-full max-w-md flex flex-col gap-7">

          <div className="w-16 h-px bg-border/50 self-center" />

          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex flex-col gap-1 animate-message-in ${
                msg.role === 'user' ? 'items-end pl-10' : 'items-start pr-10'
              }`}
            >
              <span className="text-[0.58rem] tracking-[0.14em] uppercase text-foreground/28 font-medium">
                {msg.role === 'user' ? 'you' : 'maya'}
              </span>

              <p className={`text-sm leading-relaxed text-foreground/68 ${
                msg.role === 'user' ? 'text-right' : 'text-left'
              }`}>
                {msg.text.split(' ').map((word, wi) => (
                  <span
                    key={wi}
                    className="inline word-reveal"
                    style={{ animationDelay: `${Math.min(wi * 28, 1400)}ms` }}
                  >
                    {word}{' '}
                  </span>
                ))}
              </p>
            </div>
          ))}

          <div ref={transcriptEndRef} />
        </div>
      )}

      {/* ---- Mic error (fixed at bottom) ---- */}
      {micError && (
        <p className="fixed bottom-8 left-0 right-0 text-xs text-red-600/55 text-center px-8">
          {micError}. Allow microphone access in your browser and try again.
        </p>
      )}

    </div>
  )
}

export default App
