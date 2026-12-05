import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowDownToLine, ArrowRight, ArrowUpRight, ChevronDown, CircleAlert, ImagePlus,
  Layers2, LoaderCircle, MoveHorizontal, ScanLine, Sparkles, X,
} from 'lucide-react'
import './style.css'

const sample = { original: '/example.jpg', cutout: '/example-cutout.png', name: 'example.jpg' }
const formats = ['image/jpeg', 'image/png', 'image/webp']
const inputSizes = [192, 256, 320, 384, 512]

function useObjectUrl(file) {
  const [value, setValue] = useState(null)
  useEffect(() => {
    if (!file) {
      setValue(null)
      return
    }
    const url = URL.createObjectURL(file)
    setValue({ file, url })
    return () => URL.revokeObjectURL(url)
  }, [file])
  return value?.file === file ? value.url : null
}

function downloadName(name) {
  return name.replace(/\.[^.]+$/, '') + '-cutout.png'
}

function uploadError(file) {
  if ((file.type && !formats.includes(file.type)) ||
      (!file.type && !/\.(jpe?g|png|webp)$/i.test(file.name))) {
    return 'Choose a JPG, PNG, or WebP image.'
  }
  if (file.size === 0) return 'This file is empty.'
  if (file.size > 15 * 1024 * 1024) return 'Choose an image that is 15 MB or smaller.'
  return ''
}

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` :
    `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function Preview({ original, cutout, mode, slider, setSlider }) {
  const comparison = mode === 'Compare' && original && cutout
  return (
    <div className={`canvas ${comparison ? 'canvas-comparison' : ''}`} style={{ '--split': `${slider}%` }}>
      {cutout && mode !== 'Original' && <img className="artwork" src={cutout} alt="Transparent cutout" />}
      {original && (comparison || !cutout || mode === 'Original') &&
        <img className={`artwork ${comparison ? 'clipped' : ''}`} src={original} alt="Original image" />}
      {!original && <div className="empty-preview"><Layers2 size={29} /><span>Preview appears here</span></div>}
      {comparison && <>
        <span className="image-label before">Before</span>
        <span className="image-label after">After</span>
        <div className="divider" aria-hidden="true"><span><MoveHorizontal size={17} /></span></div>
        <input className="comparison-input" type="range" min="0" max="100" value={slider}
          aria-label="Original and cutout comparison" onChange={event => setSlider(Number(event.target.value))} />
      </>}
    </div>
  )
}

function App() {
  const picker = useRef(null)
  const operation = useRef(null)
  const dragDepth = useRef(0)
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [mode, setMode] = useState('Compare')
  const [slider, setSlider] = useState(50)
  const [resolution, setResolution] = useState(320)
  const [edge, setEdge] = useState('soft')
  const [example, setExample] = useState(true)
  const inputUrl = useObjectUrl(file)
  const resultUrl = useObjectUrl(result)

  useEffect(() => {
    return () => operation.current?.abort()
  }, [])

  function selectFile(chosen) {
    if (!chosen) return
    const invalid = uploadError(chosen)
    if (invalid) {
      setError(invalid)
      return
    }
    operation.current?.abort()
    operation.current = null
    setFile(chosen)
    setResult(null)
    setBusy(false)
    setExample(false)
    setError('')
    setMode('Original')
    setSlider(50)
  }

  function reset() {
    operation.current?.abort()
    operation.current = null
    setBusy(false)
    setFile(null)
    setResult(null)
    setError('')
    setExample(true)
    setMode('Compare')
    setSlider(50)
  }

  async function removeBackground(chosen = file, loadExample = false) {
    if (!chosen && !loadExample) return
    operation.current?.abort()
    const request = new AbortController()
    operation.current = request
    setBusy(true)
    setError('')
    setResult(null)
    try {
      if (loadExample) {
        const response = await fetch(sample.original, { signal: request.signal })
        if (!response.ok) throw new Error('The example image could not be loaded.')
        chosen = new File([await response.blob()], sample.name, { type: 'image/jpeg' })
        setFile(chosen)
        setExample(false)
        setMode('Original')
      }
      const form = new FormData()
      form.append('file', chosen)
      form.append('resolution', String(resolution))
      if (edge === 'crisp') form.append('threshold', '0.5')
      const response = await fetch('/api/remove-background', { method: 'POST', body: form, signal: request.signal })
      if (!response.ok) {
        const data = await response.json().catch(() => null)
        throw new Error(typeof data?.detail === 'string' ? data.detail :
          `The server could not process this image (${response.status}).`)
      }
      const png = await response.blob()
      if (png.type !== 'image/png') throw new Error('The server returned an unexpected image format.')
      setResult(png)
      setMode('Compare')
      setSlider(50)
    } catch (error) {
      if (error.name !== 'AbortError') setError(error instanceof TypeError ?
        'Could not reach FastAPI. Check the server and try again.' : error.message)
    } finally {
      if (operation.current === request) {
        operation.current = null
        setBusy(false)
      }
    }
  }

  const original = example ? sample.original : inputUrl
  const cutout = example ? sample.cutout : resultUrl
  const filename = example ? sample.name : file?.name

  return (
    <div className="site">
      <header className="site-header">
        <div className="header-inner">
          <div className="brand"><span className="brand-mark"><ScanLine size={22} strokeWidth={2.1} /></span> Background Remover</div>
        </div>
      </header>

      <main className="layout">
        <section className="intro" aria-labelledby="page-title">
          <h1 id="page-title">Simple background remover</h1>
          <p>
            Upload an image and download a transparent PNG at its original size. In <strong>Processing options</strong>,
            choose a smaller model input size for speed or a larger one for fine detail.
            Soft edges blend transparency, while a hard cutout gives a sharp outline.
          </p>
        </section>

        <div className="workspace">
          <section className="panel input-panel" aria-labelledby="upload-title">
            <div className="panel-heading">
              <h2 id="upload-title">Your image</h2>
              <ImagePlus size={19} className="heading-icon" />
            </div>
            <div className={`drop-zone ${dragging ? 'dragging' : ''}`}
              onDragEnter={event => {
                event.preventDefault()
                dragDepth.current += 1
                setDragging(true)
              }}
              onDragOver={event => event.preventDefault()}
              onDragLeave={event => {
                event.preventDefault()
                dragDepth.current = Math.max(0, dragDepth.current - 1)
                if (!dragDepth.current) setDragging(false)
              }}
              onDrop={event => {
                event.preventDefault()
                dragDepth.current = 0
                setDragging(false)
                selectFile(event.dataTransfer.files[0])
              }}>
              <input ref={picker} type="file" accept="image/png,image/jpeg,image/webp" hidden
                onChange={event => {
                  selectFile(event.target.files[0])
                  event.target.value = ''
                }} />
              <div className="upload-mark"><ImagePlus size={25} strokeWidth={1.65} /></div>
              <button className="upload-button" type="button" onClick={() => picker.current.click()}>
                {file ? 'Choose another image' : 'Choose an image'}
              </button>
              <p>or drag and drop it here</p>
              <span className="format-note">JPG, PNG, WEBP · UP TO 15 MB</span>
            </div>

            {file ? <div className="file-info">
              <span title={file.name}>{file.name}</span><small>{formatSize(file.size)}</small>
              <button type="button" className="icon-button" aria-label="Clear image" onClick={reset}><X size={16} /></button>
            </div> : <button type="button" className="sample-button" disabled={busy} onClick={() => removeBackground(null, true)}>
              Try the example <ArrowRight size={15} />
            </button>}

            <details className="settings">
              <summary>Processing options <ChevronDown size={16} /></summary>
              <div className="settings-row">
                <label>Model input size
                  <select value={resolution} onChange={event => setResolution(Number(event.target.value))} disabled={busy}>
                    {inputSizes.map(size => <option key={size} value={size}>{size} px</option>)}
                  </select>
                </label>
                <label>Mask edges
                  <select value={edge} onChange={event => setEdge(event.target.value)} disabled={busy}>
                    <option value="soft">Soft</option><option value="crisp">Hard cutout</option>
                  </select>
                </label>
              </div>
            </details>
            {error && <p role="alert" className="error"><CircleAlert size={17} />{error}</p>}
            <button type="button" className="run-button" disabled={!file || busy} onClick={() => removeBackground()}>
              {busy ? <LoaderCircle size={17} className="spin" /> : <Sparkles size={17} />}
              {busy ? 'Removing background…' : 'Remove background'}
            </button>
          </section>

          <section className="panel output-panel" aria-labelledby="preview-title" aria-busy={busy}>
            <div className="panel-heading output-heading">
              <h2 id="preview-title">Preview</h2>
              <div className="toggle" role="group" aria-label="Preview mode">
                {['Compare', 'Original', 'Cutout'].map(view => (
                  <button type="button" key={view} onClick={() => setMode(view)}
                    aria-pressed={view === mode} disabled={view === 'Original' ? !original : !cutout}>
                    {view}
                  </button>
                ))}
              </div>
            </div>
            <Preview original={original} cutout={cutout} mode={mode} slider={slider} setSlider={setSlider} />
            <div className="result-actions">
              <div className="result-text" aria-live="polite">
                <strong>{example ? 'Example result' : busy ? 'Processing image' : result ? 'Your cutout is ready' : 'Awaiting cutout'}</strong>
                <span>{example ? 'Generated with the pretrained U²-NetP model' : result ? 'Transparent PNG · original dimensions' : 'The original image stays visible here.'}</span>
              </div>
              {cutout ? <a className="download" href={cutout} download={downloadName(filename)}>
                <ArrowDownToLine size={17} /> Download PNG
              </a> : <button type="button" className="download" disabled>
                <ArrowDownToLine size={17} /> Download PNG
              </button>}
            </div>
          </section>
        </div>

        <footer className="footer">
          <span>Your images are processed on the local server.</span>
          <a href="/docs" target="_blank" rel="noreferrer">API documentation <ArrowUpRight size={14} /></a>
        </footer>
      </main>
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)
