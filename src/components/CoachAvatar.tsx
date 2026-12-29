import { useEffect, useId, useRef, useState } from 'react';
import * as THREE from 'three';
import { buildCoachAvatar3DAstra } from './coachAvatar3D';

export type CoachMood = 'calm' | 'strict' | 'brutal' | 'furious';

interface CoachAvatarProps {
  mood?: CoachMood;
  size?: number;
  className?: string;
}

const MOOD_RING_CLASS: Record<CoachMood, string> = {
  calm: 'ring-emerald-400/50 shadow-[0_0_20px_rgba(16,185,129,0.28)]',
  strict: 'ring-amber-400/55 shadow-[0_0_20px_rgba(245,158,11,0.28)]',
  brutal: 'ring-rose-500/55 shadow-[0_0_22px_rgba(244,63,94,0.3)]',
  furious: 'ring-orange-500/70 shadow-[0_0_26px_rgba(255,45,85,0.42)]',
};

const MOOD_PALETTE: Record<
  CoachMood,
  {
    ringStart: string;
    ringMid: string;
    ringEnd: string;
    visorStart: string;
    visorEnd: string;
    eye: string;
    crest: string;
    bgTop: string;
  }
> = {
  calm: {
    ringStart: '#34d399',
    ringMid: '#22d3ee',
    ringEnd: '#6366f1',
    visorStart: '#10b981',
    visorEnd: '#22d3ee',
    eye: '#ecfdf5',
    crest: '#34d399',
    bgTop: '#0f2326',
  },
  strict: {
    ringStart: '#f59e0b',
    ringMid: '#fb923c',
    ringEnd: '#8b5cf6',
    visorStart: '#f59e0b',
    visorEnd: '#f97316',
    eye: '#fffbeb',
    crest: '#fbbf24',
    bgTop: '#241b12',
  },
  brutal: {
    ringStart: '#f43f5e',
    ringMid: '#f59e0b',
    ringEnd: '#8b5cf6',
    visorStart: '#fb7185',
    visorEnd: '#f43f5e',
    eye: '#fff1f2',
    crest: '#fbbf24',
    bgTop: '#261422',
  },
  furious: {
    ringStart: '#ff1e42',
    ringMid: '#f97316',
    ringEnd: '#ef4444',
    visorStart: '#ff1e42',
    visorEnd: '#fb923c',
    eye: '#ffffff',
    crest: '#fde047',
    bgTop: '#330c14',
  },
};

function CoachAvatarSvgFallback({
  mood,
  size,
  className = '',
}: {
  mood: CoachMood;
  size: number;
  className?: string;
}) {
  const uid = useId().replace(/:/g, '');
  const p = MOOD_PALETTE[mood];
  const bgId = `coach-bg-${uid}`;
  const ringId = `coach-ring-${uid}`;
  const visorId = `coach-visor-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 80 80"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label={`Coach Luna avatar (${mood})`}
    >
      <defs>
        <radialGradient id={bgId} cx="50%" cy="32%" r="68%">
          <stop offset="0%" stopColor={p.bgTop} />
          <stop offset="100%" stopColor="#07090f" />
        </radialGradient>
        <linearGradient id={ringId} x1="8" y1="8" x2="72" y2="72" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor={p.ringStart} />
          <stop offset="50%" stopColor={p.ringMid} />
          <stop offset="100%" stopColor={p.ringEnd} />
        </linearGradient>
        <linearGradient id={visorId} x1="22" y1="34" x2="58" y2="46" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor={p.visorStart} />
          <stop offset="100%" stopColor={p.visorEnd} />
        </linearGradient>
      </defs>
      <circle cx="40" cy="40" r="37" fill={`url(#${bgId})`} stroke={`url(#${ringId})`} strokeWidth="2.6" />
      <path d="M16 70C20 58 29 54 40 54C51 54 60 58 64 70" fill="#0f172a" stroke="#334155" strokeWidth="1.8" />
      <path d="M22 36C22 23 30 16 40 16C50 16 58 23 58 36V44C58 51 51 56 40 56C29 56 22 51 22 44V36Z" fill="#111827" stroke="#475569" strokeWidth="1.8" />
      <path d="M43 21.3C40.5 21.3 38.7 23.1 38.7 25.3C38.7 27.5 40.5 29.3 43 29.3C41.2 29.7 39.2 29.3 37.8 28C36 26.3 36 23.6 37.8 21.9C39.2 20.6 41.2 20.5 43 21.3Z" fill={p.crest} />
      <path d="M25 35L36 38H44L55 35L53 43L43 44.5H37L27 43L25 35Z" fill={`url(#${visorId})`} />
      <path d="M28.8 38.4L36 40.3L35.2 41.9L28.6 40.4Z" fill={p.eye} />
      <path d="M51.2 38.4L44 40.3L44.8 41.9L51.4 40.4Z" fill={p.eye} />
    </svg>
  );
}

/**
 * Interactive 3D Three.js Coach Luna Avatar (winning Codex Astra sculpt).
 * Renders a live animated WebGL 3D character with cursor tracking for portraits >= 32px,
 * and falls back cleanly to a lightweight vector badge for tiny icons or non-WebGL browsers.
 */
export function CoachAvatar({
  mood = 'brutal',
  size = 44,
  className = '',
}: CoachAvatarProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const moodRef = useRef<CoachMood>(mood);
  const [webglFailed, setWebglFailed] = useState(false);

  useEffect(() => {
    moodRef.current = mood;
  }, [mood]);

  const use3D = size >= 32 && !webglFailed;

  useEffect(() => {
    if (!use3D) return;
    const host = hostRef.current;
    if (!host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'default',
      });
    } catch {
      setWebglFailed(true);
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(size, size, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.setClearColor(0x070b14, 1);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 40);
    camera.position.set(0, 0.15, 4.1);
    camera.lookAt(0, 0.05, 0);

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 1.1);
    const key = new THREE.DirectionalLight(0xffffff, 1.9);
    key.position.set(3, 4, 5);
    const rim = new THREE.DirectionalLight(0x93c5fd, 1.1);
    rim.position.set(-3, 2, -3);
    scene.add(hemi, key, rim);

    const avatar = buildCoachAvatar3DAstra(moodRef.current);
    scene.add(avatar.group);

    const pointer = { x: 0, y: 0 };
    const handlePointerMove = (e: PointerEvent) => {
      const rect = host.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const dx = (e.clientX - cx) / Math.max(180, window.innerWidth * 0.35);
      const dy = -(e.clientY - cy) / Math.max(180, window.innerHeight * 0.35);
      pointer.x = Math.max(-1, Math.min(1, dx));
      pointer.y = Math.max(-1, Math.min(1, dy));
    };
    window.addEventListener('pointermove', handlePointerMove, { passive: true });

    let isVisible = true;
    const observer =
      typeof IntersectionObserver !== 'undefined'
        ? new IntersectionObserver(
            (entries) => {
              isVisible = entries[0]?.isIntersecting ?? true;
            },
            { threshold: 0.05 }
          )
        : null;
    observer?.observe(host);

    const start = performance.now();
    let rafId = 0;

    const renderLoop = (now: number) => {
      rafId = window.requestAnimationFrame(renderLoop);
      if (!isVisible || document.hidden) return;
      const elapsed = (now - start) / 1000;
      avatar.update(elapsed, moodRef.current, pointer);
      renderer.render(scene, camera);
    };
    rafId = window.requestAnimationFrame(renderLoop);

    return () => {
      window.cancelAnimationFrame(rafId);
      observer?.disconnect();
      window.removeEventListener('pointermove', handlePointerMove);
      avatar.dispose();
      scene.remove(avatar.group);
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
    };
  }, [size, use3D]);

  if (!use3D) {
    return <CoachAvatarSvgFallback mood={mood} size={size} className={className} />;
  }

  return (
    <div
      ref={hostRef}
      style={{ width: size, height: size }}
      aria-label={`Coach Luna 3D avatar (${mood})`}
      className={`overflow-hidden rounded-full bg-[#070b14] ring-1 ${MOOD_RING_CLASS[mood]} ${className}`}
    />
  );
}
