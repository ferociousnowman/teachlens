import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, apiBase, artifact, jsonRequest,
  type ChatResponse, type Chunks, type Citation, type Events, type Frames,
  type Gestures, type Lecture, type Notes, type PublicQuiz, type QuizResult,
  type Transcript, type Visuals,
} from './api'
import './App.css'

type Page = 'home' | 'lecture' | 'upload' | 'quiz'
type Lane = 'topic' | 'board' | 'gesture'
type TimelineItem = { id: string; start: number; end: number; lane: Lane; title: string; detail: string }
type Message = { role: 'user' | 'assistant'; text: string; citations?: Citation[] }
type LectureData = {
  transcript: Transcript | null; chunks: Chunks | null; events: Events | null
  gestures: Gestures | null; visuals: Visuals | null; notes: Notes | null; frames: Frames | null
}

const emptyData: LectureData = { transcript: null, chunks: null, events: null, gestures: null, visuals: null, notes: null, frames: null }
const preferredId = import.meta.env.VITE_LECTURE_ID || ''
const stamp = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
const cleanTitle = (raw?: string) => (raw || '')
  .replace(/\.(mp4|mov|mkv|webm|avi|m4v)$/i, '')
  .replace(/^\s*[\w-]+\.(com|net|org|io|in|cc|app|to)\b[\s_-]*/i, '')
  .replace(/\b(144|240|360|480|720|1080|1440|2160)p\b/gi, '')
  .replace(/[\p{Extended_Pictographic}\uFE0F]/gu, '')
  .replace(/\s+_+\s+/g, ' · ')
  .replace(/_+/g, ' ')
  .replace(/\s+([,|])/g, '$1')
  .replace(/\s{2,}/g, ' ')
  .replace(/[\s,|·-]+$/, '')
  .trim()
const short = (text: string, max = 42) => text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text
const messageOf = (cause: unknown) => cause instanceof Error ? cause.message : 'Something went wrong'

function putVideo(url: string, headers: Record<string, string>, file: File, onProgress: (percent: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest()
    request.open('PUT', url)
    Object.entries(headers).forEach(([name, value]) => request.setRequestHeader(name, value))
    request.upload.onprogress = event => {
      if (event.lengthComputable) onProgress(Math.round(event.loaded / event.total * 100))
    }
    request.onload = () => request.status >= 200 && request.status < 300
      ? resolve()
      : reject(new Error(`Video upload failed (${request.status})`))
    request.onerror = () => reject(new Error('Video upload failed. Check your connection and try again.'))
    request.send(file)
  })
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const shapes: Record<string, React.ReactNode> = {
    play: <path d="m8 5 11 7-11 7V5Z"/>,
    upload: <><path d="M12 16V3m0 0 5 5m-5-5L7 8"/><path d="M4 16v4h16v-4"/></>,
    book: <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21V5.5Z"/><path d="M4 18.5A2.5 2.5 0 0 1 6.5 16H20"/></>,
    grid: <><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
    quiz: <><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 8h8M8 12h8M8 16h5"/></>,
    spark: <path d="m12 2 1.8 7.2L21 11l-7.2 1.8L12 20l-1.8-7.2L3 11l7.2-1.8L12 2Z"/>,
    send: <><path d="m21 3-9 18-2-8-8-2 19-8Z"/><path d="M10 13 21 3"/></>,
    arrow: <path d="M5 12h14m-6-6 6 6-6 6"/>,
    clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
    check: <path d="m5 12 4 4L19 6"/>,
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{shapes[name]}</svg>
}

function buildTimeline(data: LectureData): TimelineItem[] {
  const topics: TimelineItem[] = (data.chunks?.chunks || []).map(chunk => ({
    id: chunk.chunk_id, start: chunk.start, end: chunk.end, lane: 'topic',
    title: short(chunk.topic || chunk.text.replace(/^Speech:\s*/, ''), 28), detail: chunk.topic || chunk.text,
  }))
  const board: TimelineItem[] = (data.visuals?.frames || []).flatMap(frame => {
    const visible = [...new Set([...frame.equations.map(equation => equation.latex),
      ...(frame.regions || []).map(region => region.text)].filter(Boolean))]
    return visible.length ? [{
      id: frame.frame_id, start: frame.t, end: frame.t + 5, lane: 'board' as const,
      title: short(visible.join(' · '), 28), detail: visible.join(' | '),
    }] : []
  })
  const gestures: TimelineItem[] = data.events?.events.length
    ? data.events.events.map(event => ({ id: event.id, start: event.start, end: event.end, lane: 'gesture', title: short(event.summary, 27), detail: event.target?.text || event.summary }))
    : (data.gestures?.events || []).map(event => ({ id: event.id, start: event.start, end: event.end, lane: 'gesture', title: event.label.replaceAll('_', ' '), detail: event.label }))
  return [...topics, ...board, ...gestures]
}

function App() {
  const [page, setPage] = useState<Page>('lecture')
  const [tab, setTab] = useState<'transcript' | 'notes' | 'frames'>('transcript')
  const [lectures, setLectures] = useState<Lecture[]>([])
  const [lectureId, setLectureId] = useState('')
  const [lecture, setLecture] = useState<Lecture | null>(null)
  const [data, setData] = useState<LectureData>(emptyData)
  const [videoUrl, setVideoUrl] = useState('')
  const [time, setTime] = useState(0)
  const [draft, setDraft] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [chatLoading, setChatLoading] = useState(false)
  const [chatError, setChatError] = useState('')
  const [apiError, setApiError] = useState('')
  const [lectureLoading, setLectureLoading] = useState(true)
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadBusy, setUploadBusy] = useState(false)
  const [uploadPhase, setUploadPhase] = useState<'preparing' | 'uploading' | 'processing'>('preparing')
  const [uploadPercent, setUploadPercent] = useState<number | null>(null)
  const [uploadError, setUploadError] = useState('')
  const [uploadNotice, setUploadNotice] = useState('')
  const [quiz, setQuiz] = useState<PublicQuiz | null>(null)
  const [quizResult, setQuizResult] = useState<QuizResult | null>(null)
  const [quizBusy, setQuizBusy] = useState(false)
  const [quizError, setQuizError] = useState('')
  const [answers, setAnswers] = useState<Record<number, number>>({})
  const player = useRef<HTMLVideoElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const chatEnd = useRef<HTMLDivElement>(null)

  const refreshLectures = useCallback(async () => {
    const items = await api<Lecture[]>('/lectures')
    setLectures(items)
    return items
  }, [])

  useEffect(() => {
    api<Lecture[]>('/lectures').then(items => {
      setLectures(items)
      setLectureId(current => current || (items.find(item => item.lecture_id === preferredId)?.lecture_id || items[0]?.lecture_id || ''))
      if (!items.length) setLectureLoading(false)
    }).catch(cause => { setApiError(messageOf(cause)); setLectureLoading(false) })
  }, [])

  const loadLecture = useCallback(async (id: string) => {
    try {
      const [current, transcript, chunks, events, gestures, visuals, notes, frames, video] = await Promise.all([
        api<Lecture>(`/lectures/${encodeURIComponent(id)}`),
        artifact<Transcript>(id, 'transcript.json'), artifact<Chunks>(id, 'chunks.json'),
        artifact<Events>(id, 'events.json'), artifact<Gestures>(id, 'gestures.json'),
        artifact<Visuals>(id, 'visuals.json'), artifact<Notes>(id, 'notes.json'),
        artifact<Frames>(id, 'frames.json'),
        api<{ url: string }>(`/lectures/${encodeURIComponent(id)}/video-url`).catch(() => null),
      ])
      setLecture(current)
      setData({ transcript, chunks, events, gestures, visuals, notes, frames })
      setVideoUrl(video?.url || '')
      setApiError('')
    } catch (cause) { setApiError(messageOf(cause)) }
    finally { setLectureLoading(false) }
  }, [])

  useEffect(() => {
    if (!lectureId) return
    void loadLecture(lectureId)
  }, [lectureId, loadLecture])

  useEffect(() => {
    if (!lectureId || lecture?.status !== 'processing') return
    const timer = window.setInterval(() => {
      void api<Lecture>(`/lectures/${encodeURIComponent(lectureId)}`).then(current => {
        if (current.status === 'ready' || current.status === 'failed') void loadLecture(lectureId)
        else setLecture(current)
      }).catch(cause => setApiError(messageOf(cause)))
    }, 5000)
    return () => window.clearInterval(timer)
  }, [lectureId, lecture?.status, loadLecture])

  useEffect(() => { chatEnd.current?.scrollIntoView({ block: 'nearest' }) }, [messages])
  useEffect(() => {
    if (page === 'lecture' && player.current && Math.abs(player.current.currentTime - time) > 1) player.current.currentTime = time
  }, [page, time, videoUrl])

  const duration = Math.max(1, lecture?.duration || data.transcript?.segments.at(-1)?.end || data.frames?.frames.at(-1)?.t || 1)
  const timeline = useMemo(() => buildTimeline(data), [data])
  const ticks = Array.from({ length: 6 }, (_, index) => duration * index / 5)
  const suggestions = ['What is a linear equation?', 'What does the lecture say about transposing rules?', 'What are quadratic equations?']

  function selectLecture(id: string) {
    setLecture(null); setData(emptyData); setVideoUrl(''); setTime(0); setMessages([]); setQuiz(null); setQuizResult(null)
    setApiError(''); setLectureLoading(true); setLectureId(id)
  }

  function seek(seconds: number) {
    setPage('lecture')
    setTime(seconds)
    if (player.current) player.current.currentTime = seconds
  }

  async function ask(question = draft) {
    question = question.trim()
    if (!question || !lectureId || chatLoading) return
    const history = messages.map(({ role, text }) => ({ role, text }))
    setMessages(current => [...current, { role: 'user', text: question }])
    setDraft(''); setChatError(''); setChatLoading(true)
    try {
      const result = await api<ChatResponse>('/chat', jsonRequest({ lecture_id: lectureId, question, at_time: time, level: 'standard', history }))
      setMessages(current => [...current, { role: 'assistant', text: result.answer, citations: result.citations }])
    } catch (cause) { setChatError(messageOf(cause)) }
    finally { setChatLoading(false) }
  }

  async function uploadAndProcess() {
    if (!uploadFile || uploadBusy) return
    setUploadBusy(true); setUploadPhase('preparing'); setUploadPercent(null); setUploadError(''); setUploadNotice('')
    try {
      const request = await api<{ lecture_id: string; video: { url: string; headers: Record<string, string> } }>('/lectures/upload-url', jsonRequest({ title: uploadFile.name.replace(/\.[^.]+$/, ''), filename: uploadFile.name, content_type: uploadFile.type || 'video/mp4' }))
      setUploadPhase('uploading')
      await putVideo(request.video.url, request.video.headers, uploadFile, setUploadPercent)
      setUploadPercent(100); setUploadPhase('processing')
      await api<Lecture>(`/lectures/${encodeURIComponent(request.lecture_id)}/process`, jsonRequest({ fresh: false }))
      await refreshLectures()
      selectLecture(request.lecture_id)
      setUploadFile(null)
      if (fileInput.current) fileInput.current.value = ''
      setUploadNotice('Video uploaded. Your lecture is being prepared in the lecture workspace.')
    } catch (cause) { setUploadError(messageOf(cause)) }
    finally { setUploadBusy(false) }
  }

  async function createQuiz() {
    if (!lectureId || quizBusy) return
    setQuizBusy(true); setQuizError(''); setQuizResult(null); setAnswers({})
    try { setQuiz(await api<PublicQuiz>(`/lectures/${encodeURIComponent(lectureId)}/quiz`, jsonRequest({ n: 5, level: 'standard' }))) }
    catch (cause) { setQuizError(messageOf(cause)) }
    finally { setQuizBusy(false) }
  }

  async function submitQuiz() {
    if (!quiz || quizBusy) return
    setQuizBusy(true); setQuizError('')
    try {
      setQuizResult(await api<QuizResult>(`/quizzes/${encodeURIComponent(quiz.quiz_id)}/submit`, jsonRequest({ user: 'demo-student', answers: quiz.questions.map((_, index) => answers[index] ?? null) })))
    } catch (cause) { setQuizError(messageOf(cause)) }
    finally { setQuizBusy(false) }
  }

  const nav: { page: Page; label: string; icon: string }[] = [
    { page: 'home', label: 'Overview', icon: 'grid' }, { page: 'lecture', label: 'Lecture workspace', icon: 'play' },
    { page: 'upload', label: 'Upload your video', icon: 'upload' }, { page: 'quiz', label: 'Practice quiz', icon: 'quiz' },
  ]
  const title = cleanTitle(lecture?.title) || 'Select a lecture'

  return <div className="shell">
    <aside className="sidebar">
      <button className="brand" onClick={() => setPage('home')}><span className="brand-icon"><Icon name="book" size={19}/></span><span>Teach<span className="accent">Lens</span><small>LECTURE INTELLIGENCE</small></span></button>
      <div className="nav-label">WORKSPACE</div>
      <nav aria-label="Main navigation">{nav.map(item => <button key={item.page} className={`nav-item ${page === item.page ? 'active' : ''}`} onClick={() => setPage(item.page)}><Icon name={item.icon}/>{item.label}</button>)}</nav>
      <div className="sidebar-spacer"/>
      <div className="sidebar-foot"><span className={`online-dot ${apiError ? 'offline' : ''}`}/>{apiError ? 'API unavailable' : 'Live lecture data'}<small>{apiBase}</small></div>
    </aside>
    <div className="main">
      <header className="topbar">
        <div className="breadcrumb">TeachLens <span>/</span> <strong>{nav.find(item => item.page === page)?.label}</strong></div>
        <div className="top-actions"><span className="mode-label">{lecture?.status?.toUpperCase() || 'API'}</span></div>
      </header>
      {apiError && <div className="app-error" role="alert">{apiError} <button onClick={() => { void refreshLectures().then(items => { if (items.length && !lectureId) selectLecture(items[0].lecture_id); else if (lectureId) void loadLecture(lectureId) }).catch(cause => setApiError(messageOf(cause))) }}>Retry</button></div>}
      {page === 'home' && <main className="content home">
        <span className="eyebrow">YOUR LEARNING SPACE</span><h1>Make every lecture<br/><em>easy to revisit.</em></h1>
        <p className="lede">Explore what was said and shown, connected to the exact moment in the recording.</p>
        <div className="actions"><button className="btn primary" onClick={() => setPage('lecture')} disabled={!lecture}>Open lecture <Icon name="arrow" size={16}/></button><button className="btn secondary" onClick={() => setPage('upload')}>Upload a recording</button></div>
        <div className="features"><div><Icon name="clock"/><h3>One connected timeline</h3><p>Jump to transcript, board, and gesture moments when those outputs are available.</p></div><div><Icon name="spark"/><h3>Ask the lecture</h3><p>Answers point back to supporting moments.</p></div><div><Icon name="quiz"/><h3>Check understanding</h3><p>Generate practice questions from the processed lecture.</p></div></div>
        {lecture && <button className="featured" onClick={() => setPage('lecture')}><div className="featured-art"><span>PROCESSED LECTURE</span><strong>{short(title, 75)}</strong></div><div><span className="eyebrow">SELECTED LECTURE</span><h2>{title}</h2><p>{stamp(duration)} recording · {lecture.status}</p><span className="link">Enter workspace <Icon name="arrow" size={16}/></span></div></button>}
      </main>}
      {page === 'lecture' && <main className="lecture">
        <div className="page-head"><div><span className="eyebrow">LECTURE / {lectureId || 'NONE SELECTED'}</span><h1>{title}</h1><p>{lectureLoading ? 'Loading lecture…' : lecture ? `Lecture status: ${lecture.status}` : 'Choose or upload a lecture to begin.'}</p></div><div className="lecture-tools">{lectures.length > 1 && <select aria-label="Select lecture" value={lectureId} onChange={event => selectLecture(event.target.value)}>{lectures.map(item => <option key={item.lecture_id} value={item.lecture_id}>{cleanTitle(item.title)}</option>)}</select>}<button className="btn secondary" onClick={() => setPage('upload')}><Icon name="upload" size={15}/> Upload your video</button><span className="duration"><Icon name="clock" size={15}/> {stamp(duration)}</span></div></div>
        <div className="lecture-grid"><div className="lecture-left">
          <section className="panel video-panel"><div className="video-area">{videoUrl ? <video ref={player} src={videoUrl} controls preload="metadata" onTimeUpdate={event => setTime(event.currentTarget.currentTime)} onError={() => setApiError('The video link could not be opened. Refresh the lecture to get a new link.')}/> : <div className="video-empty"><span className="eyebrow">LECTURE VIDEO</span><h2>{lectureLoading ? 'Loading video…' : 'Video is not ready yet'}</h2><p>{lecture ? 'The ingest stage must finish before playback is available.' : 'Choose a lecture from the API.'}</p></div>}</div><div className="video-footer"><span>{title}</span><span>{stamp(time)} / {stamp(duration)}</span></div></section>
          <section className="panel timeline"><div className="section-head"><div><span className="eyebrow">EXPLORE THE LECTURE</span><h2>One timeline, every available signal</h2></div><small>Select an event to seek</small></div><div className="ruler">{ticks.map((tick, index) => <span key={index}>{stamp(tick)}</span>)}</div>{(['topic', 'board', 'gesture'] as Lane[]).map(lane => <div className="lane" key={lane}><span className={`lane-title ${lane}`}>{lane === 'topic' ? 'Topics' : lane === 'board' ? 'Board' : 'Gestures'}</span><div className="track"><span className="playhead" style={{ left: `${Math.min(100, time / duration * 100)}%` }}/>{timeline.filter(item => item.lane === lane).map(item => <button key={item.id} className={`event ${lane}`} style={{ left: `${Math.min(100, item.start / duration * 100)}%`, width: `${Math.max(1.2, (item.end - item.start) / duration * 100)}%` }} title={`${stamp(item.start)} · ${item.detail}`} aria-label={`Jump to ${item.title} at ${stamp(item.start)}`} onClick={() => seek(item.start)}>{item.title}</button>)}{!timeline.some(item => item.lane === lane) && <span className="track-empty">{lane === 'topic' ? 'No knowledge chunks yet' : `${lane === 'board' ? 'Visual analysis' : 'Gesture analysis'} not available`}</span>}</div></div>)}<p className="timeline-tip"><Icon name="spark" size={14}/> Only signals produced by the pipeline appear here.</p></section>
          <section className="panel sources"><div className="tabs"><button className={tab === 'transcript' ? 'active' : ''} onClick={() => setTab('transcript')}>Transcript ({data.transcript?.segments.length || 0})</button><button className={tab === 'notes' ? 'active' : ''} onClick={() => setTab('notes')}>Study notes ({data.notes?.notes.length || 0})</button><button className={tab === 'frames' ? 'active' : ''} onClick={() => setTab('frames')}>Keyframes ({data.frames?.frames.length || 0})</button></div><div className="source-list">{tab === 'transcript' && (data.transcript?.segments.length ? data.transcript.segments.map(line => <button key={line.id} className={`transcript-line ${time >= line.start && time < line.end ? 'current' : ''}`} onClick={() => seek(line.start)}><span>{stamp(line.start)}</span><p>{line.text}</p></button>) : <p className="empty-state">The transcript is not available yet.</p>)}{tab === 'notes' && (data.notes?.notes.length ? data.notes.notes.map(note => <button key={note.id} className="note" onClick={() => seek(note.start)}><span>{stamp(note.start)}</span><div><small>{note.kind.replaceAll('_', ' ')}</small><p>{note.text}</p></div></button>) : <p className="empty-state">No source linked notes yet. Visual and gesture analysis have not produced notes for this lecture.</p>)}{tab === 'frames' && (data.frames?.frames.length ? <div className="frame-grid">{data.frames.frames.map(frame => <button key={frame.frame_id} onClick={() => seek(frame.t)}><img loading="lazy" src={`${apiBase}/lectures/${encodeURIComponent(lectureId)}/frames/${frame.frame_id}`} alt={`Lecture frame at ${stamp(frame.t)}`}/><span>{stamp(frame.t)} · {frame.reason.replaceAll('_', ' ')}</span></button>)}</div> : <p className="empty-state">No keyframes yet.</p>)}</div></section>
        </div><aside className="panel chat"><div className="chat-head"><span className="chat-icon"><Icon name="spark" size={17}/></span><div><h2>Ask TeachLens</h2><p>Answers linked to this lecture</p></div><small>{data.chunks?.chunks.length ? 'READY' : 'WAITING'}</small></div><div className="chat-scroll"><div className="chat-welcome"><Icon name="spark" size={18}/><h3>What would you like to understand?</h3><p>Ask about a concept or moment in this recording. Check answers against their cited moments.</p></div>{messages.map((message, index) => <div key={index} className={`message ${message.role}`}><small>{message.role === 'user' ? 'YOU' : 'TEACHLENS'}</small><p>{message.text}</p>{message.citations?.map((citation, i) => <button className="citation" key={i} onClick={() => seek(citation.start)}><Icon name="play" size={12}/><strong>{stamp(citation.start)}</strong><span>{citation.excerpt}</span></button>)}</div>)}{chatLoading && <div className="chat-info">Looking through the lecture…</div>}{chatError && <div className="chat-error" role="alert">{chatError}</div>}<div ref={chatEnd}/></div><div className="chat-compose"><div className="suggestions">{suggestions.map(question => <button key={question} disabled={!data.chunks?.chunks.length} onClick={() => ask(question)}>{question}</button>)}</div><form onSubmit={event => { event.preventDefault(); void ask() }}><input aria-label="Ask about the lecture" placeholder="Ask about this lecture…" value={draft} onChange={event => setDraft(event.target.value)} disabled={!data.chunks?.chunks.length}/><button type="submit" disabled={!draft.trim() || chatLoading || !data.chunks?.chunks.length} aria-label="Send question"><Icon name="send" size={17}/></button></form><small>{data.chunks?.chunks.length ? 'Answers use the processed transcript and available visual evidence.' : 'Knowledge chunks are needed before chat is available.'}</small></div></aside></div>
      </main>}
      {page === 'upload' && <main className="content utility">
        <span className="eyebrow">INSTRUCTOR WORKSPACE</span>
        <h1>Upload your own video.</h1>
        <p className="lede">Choose a recording and upload it. Your lecture will appear in the lecture workspace while it is prepared.</p>
        <section className="upload-zone" role="button" tabIndex={uploadBusy ? -1 : 0} aria-disabled={uploadBusy} onClick={() => { if (!uploadBusy) fileInput.current?.click() }} onKeyDown={event => { if (!uploadBusy && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); fileInput.current?.click() } }}>
          <span className="upload-icon"><Icon name="upload" size={32}/></span>
          <h2>{uploadFile?.name || 'Choose a lecture video'}</h2>
          <p>{uploadFile ? (uploadFile.size / 1024 / 1024).toFixed(1) + ' MB selected' : 'MP4, MOV, MKV, or WebM recording'}</p>
          <span className="btn primary">Browse files <Icon name="arrow" size={16}/></span>
        </section>
        {uploadFile && <div className="actions upload-actions">
          {uploadBusy ? <div className="upload-progress" role="progressbar" aria-label="Video upload progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={uploadPhase === 'uploading' ? uploadPercent ?? undefined : undefined} aria-valuetext={uploadPhase === 'uploading' ? uploadPercent === null ? 'Uploading video' : 'Uploading video ' + uploadPercent + '%' : uploadPhase === 'processing' ? 'Starting processing' : 'Preparing upload'}>
            <div className="upload-progress-label"><span>{uploadPhase === 'preparing' ? 'Preparing upload…' : uploadPhase === 'processing' ? 'Starting processing…' : 'Uploading video'}</span>{uploadPhase === 'uploading' && uploadPercent !== null && <strong>{uploadPercent}%</strong>}</div>
            <div className="upload-progress-track"><span className={uploadPhase === 'uploading' && uploadPercent !== null ? '' : 'indeterminate'} style={{ width: uploadPhase === 'uploading' && uploadPercent !== null ? uploadPercent + '%' : undefined }}/></div>
          </div> : <button className="btn primary upload-submit" onClick={() => void uploadAndProcess()}>Upload &amp; process <Icon name="arrow" size={16}/></button>}
        </div>}
        {uploadNotice && <p className="upload-notice" role="status">{uploadNotice}</p>}
        {uploadError && <p className="chat-error" role="alert">{uploadError}</p>}
      </main>}
      {page === 'quiz' && <main className="content utility"><span className="eyebrow">PRACTICE / {lectureId || 'NO LECTURE'}</span><h1>Check what stayed with you.</h1><p className="lede">Generate questions from the selected lecture. Quiz questions are generated from the selected lecture.</p><div className="actions"><button className="btn primary" disabled={!lecture || quizBusy || !data.transcript?.segments.length} onClick={() => void createQuiz()}>{quizBusy ? 'Working…' : quiz ? 'Generate another quiz' : 'Generate quiz'} <Icon name="arrow" size={16}/></button></div>{quizError && <p className="chat-error" role="alert">{quizError}</p>}{quiz ? <div className="quiz-grid"><div>{quiz.questions.map((question, index) => <section className="panel question" key={question.id}><div className="question-top"><span>QUESTION {String(index + 1).padStart(2, '0')}</span>{quizResult && <button onClick={() => seek(quizResult.results[index].source_time)}><Icon name="play" size={13}/> Source {stamp(quizResult.results[index].source_time)}</button>}</div><h2>{question.question}</h2><div className="choices">{question.options.map((choice, choiceIndex) => <button key={choiceIndex} className={`${answers[index] === choiceIndex ? 'chosen' : ''} ${quizResult?.results[index].answer === choiceIndex ? 'correct' : ''}`} onClick={() => { if (!quizResult) setAnswers(current => ({ ...current, [index]: choiceIndex })) }}><span>{String.fromCharCode(65 + choiceIndex)}</span>{choice}{quizResult?.results[index].answer === choiceIndex && <Icon name="check" size={16}/>}</button>)}</div>{quizResult && <p className="answer-explanation">{quizResult.results[index].explanation}</p>}</section>)}<div className="actions"><button className="btn primary" disabled={Object.keys(answers).length !== quiz.questions.length || !!quizResult || quizBusy} onClick={() => void submitQuiz()}>Check answers <Icon name="arrow" size={16}/></button></div></div><aside className="panel progress"><span className="eyebrow">YOUR PROGRESS</span><strong>{quizResult ? quizResult.score : Object.keys(answers).length} / {quiz.questions.length}</strong><p>{quizResult ? 'Questions answered correctly' : 'Questions answered'}</p><div className="progress-track"><span style={{ width: `${(quizResult ? quizResult.score : Object.keys(answers).length) / quiz.questions.length * 100}%` }}/></div></aside></div> : <p className="empty-state">No quiz has been generated for this session.</p>}</main>}
    </div><input className="hidden" type="file" accept="video/*,.mkv" ref={fileInput} disabled={uploadBusy} onChange={event => { setUploadFile(event.target.files?.[0] || null); setUploadNotice(''); setUploadError('') }}/>
  </div>
}

export default App
