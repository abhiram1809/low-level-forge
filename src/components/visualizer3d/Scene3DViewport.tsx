import { useEffect, useRef, useState } from 'react';
import { Box, Pause, Play, RotateCcw, SkipForward, SlidersHorizontal } from 'lucide-react';
import { definitions, initialParams } from './catalog';
import { maximum, type Scene3DViewportProps, type SceneDefinition } from './types';
import { mountViewport, type ViewState } from './viewport';
import './viewport.css';

export type { Scene3DViewportProps } from './types';

export function Scene3DViewport(props: Scene3DViewportProps) {
  const { spec } = props;
  const scene = definitions.find(s => s.type === spec.type);
  if (!scene) return <div className="p-4 text-sm text-slate-400">Unknown 3D scene.</div>;
  return <Player {...props} scene={scene}
    key={spec.type + JSON.stringify(spec.defaultParams) + Boolean(props.compact)} />;
}

function Player({ spec, scene, className = '', compact = false }: Scene3DViewportProps & { scene: SceneDefinition }) {
  const host = useRef<HTMLDivElement>(null);
  const tooltip = useRef<HTMLDivElement>(null);
  const engine = useRef<ReturnType<typeof mountViewport>>(null);
  const [initial] = useState(() => initialParams(scene, spec));
  const [state, setState] = useState<ViewState>({ params: initial, metric: '', formula: '' });
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [panel, setPanel] = useState(!compact);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    if (unavailable || !host.current || !tooltip.current) return;
    try {
      engine.current = mountViewport(host.current, tooltip.current, scene, initial, compact, setState, () => setUnavailable(true), () => setPlaying(false));
      if (!engine.current) setUnavailable(true);
    } catch (error) {
      console.error('Could not initialize 3D view', error);
      setUnavailable(true);
    }
    return () => {
      engine.current?.dispose();
      engine.current = null;
    };
  }, [scene, initial, compact, unavailable]);

  function play(next: boolean) {
    engine.current?.play(next);
    setPlaying(next);
  }

  if (unavailable) return (
    <div className={`forge-view ${className}`}>
      <div role="status" className="flex h-full flex-col items-center justify-center gap-2 p-5 text-center text-xs text-slate-400">
        <Box className="text-cyan-400" size={26} />
        <strong className="text-sm text-slate-100">{spec.title}</strong>
        <p>This view needs WebGL 2. Enable hardware acceleration or try another browser.</p>
        <button type="button" onClick={() => { setSpeed(1); setPlaying(true); setUnavailable(false); }}>Retry</button>
      </div>
    </div>
  );

  return (
    <section className={`forge-view ${compact ? 'forge-mini' : ''} ${className}`} aria-label={spec.title}>
      <div className="forge-stage">
        <div ref={host} className="forge-canvas" role="img" aria-label={spec.subtitle} />
        <div className="forge-readout">
          <strong>{state.metric}</strong>
          {!compact && <span>{state.formula}</span>}
        </div>
        <div ref={tooltip} hidden role="tooltip" className="forge-tooltip" />
        {!compact && <div className="forge-hint">Drag to orbit · Scroll to zoom · Right-drag to pan · Click to pin</div>}
      </div>
      <div className="forge-bar">
        <button type="button" aria-label={playing ? 'Pause' : 'Play'} title={playing ? 'Pause' : 'Play'}
          className="forge-play" onClick={() => play(!playing)}>
          {playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
        </button>
        <button type="button" aria-label="Step forward" title="Step forward"
          onClick={() => { play(false); engine.current?.step(); }}><SkipForward size={15} /></button>
        <select aria-label="Animation speed" value={speed} onChange={event => {
          const next = Number(event.target.value);
          setSpeed(next);
          engine.current?.speed(next);
        }}>
          {[0.5, 1, 2].map(value => <option key={value} value={value}>{value}×</option>)}
        </select>
        <div className="flex-1" />
        <button type="button" aria-label="Reset Camera" title="Reset Camera"
          onClick={() => engine.current?.reset()}><RotateCcw size={14} /><span>Reset Camera</span></button>
        <button type="button" aria-label="Parameters" title="Parameters" aria-expanded={panel}
          onClick={() => setPanel(!panel)}><SlidersHorizontal size={14} /><span>Parameters</span></button>
      </div>
      {panel && <div className="forge-sliders">
        {scene.controls.map(control => {
          const { key, label, min, step = 1, format } = control;
          const max = maximum(control, state.params), value = state.params[key];
          return <label key={key}>
            <span>{label}<output>{format ? format(value) : value}</output></span>
            <input type="range" aria-label={label} aria-valuetext={format?.(value)} disabled={min === max}
              min={min} max={max} step={step} value={value} onChange={event => {
                if (key === scene.advance) play(false);
                engine.current?.set(key, event.target.valueAsNumber);
              }} />
          </label>;
        })}
      </div>}
      {!compact && spec.annotations.length > 0 && <div className="forge-legend">
        {spec.annotations.map(({ label, color, detail }, i) =>
          <span key={i} title={detail} aria-label={label + ' — ' + detail}>
            <i style={{ backgroundColor: color ?? '#06b6d4' }} />{label}
          </span>)}
      </div>}
    </section>
  );
}

export default Scene3DViewport;
