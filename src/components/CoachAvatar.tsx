import { useId } from 'react';

export type CoachMood = 'calm' | 'strict' | 'brutal' | 'furious';

interface CoachAvatarProps {
  mood?: CoachMood;
  size?: number;
  className?: string;
}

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

export function CoachAvatar({
  mood = 'brutal',
  size = 44,
  className = '',
}: CoachAvatarProps) {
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

      {/* Outer medallion */}
      <circle cx="40" cy="40" r="37" fill={`url(#${bgId})`} stroke={`url(#${ringId})`} strokeWidth="2.6" />

      {/* Fury sparks for 10:30 PM escalation mode */}
      {mood === 'furious' && (
        <g stroke="#fde047" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M13 18L19 22L15 26" />
          <path d="M67 18L61 22L65 26" />
        </g>
      )}

      {/* Tactical shoulders & collar */}
      <path
        d="M16 70C20 58 29 54 40 54C51 54 60 58 64 70"
        fill="#0f172a"
        stroke="#334155"
        strokeWidth="1.8"
      />
      <path
        d="M31 55L40 62L49 55"
        stroke={p.ringStart}
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Helmet silhouette */}
      <path
        d="M22 36C22 23 30 16 40 16C50 16 58 23 58 36V44C58 51 51 56 40 56C29 56 22 51 22 44V36Z"
        fill="#111827"
        stroke="#475569"
        strokeWidth="1.8"
      />

      {/* Crescent Luna emblem */}
      <path
        d="M43 21.3C40.5 21.3 38.7 23.1 38.7 25.3C38.7 27.5 40.5 29.3 43 29.3C41.2 29.7 39.2 29.3 37.8 28C36 26.3 36 23.6 37.8 21.9C39.2 20.6 41.2 20.5 43 21.3Z"
        fill={p.crest}
      />

      {/* Tactical headset ear pods */}
      <rect x="17" y="33" width="5" height="12" rx="2.5" fill="#1e293b" stroke={p.ringStart} strokeWidth="1.4" />
      <rect x="58" y="33" width="5" height="12" rx="2.5" fill="#1e293b" stroke={p.ringStart} strokeWidth="1.4" />

      {/* Visor */}
      {mood === 'calm' ? (
        <>
          <rect x="25" y="35.5" width="30" height="8.5" rx="4" fill={`url(#${visorId})`} />
          <circle cx="33.5" cy="39.8" r="2" fill={p.eye} />
          <circle cx="46.5" cy="39.8" r="2" fill={p.eye} />
        </>
      ) : (
        <>
          <path
            d={
              mood === 'furious'
                ? 'M24 33.5L36.5 38.5H43.5L56 33.5L53.5 43.5L43 44.5H37L26.5 43.5L24 33.5Z'
                : 'M25 35L36 38H44L55 35L53 43L43 44.5H37L27 43L25 35Z'
            }
            fill={`url(#${visorId})`}
          />
          <path d="M28.8 38.4L36 40.3L35.2 41.9L28.6 40.4Z" fill={p.eye} />
          <path d="M51.2 38.4L44 40.3L44.8 41.9L51.4 40.4Z" fill={p.eye} />
        </>
      )}

      {/* Coach comms mic boom */}
      <path d="M21 44C23 49 29 51 35 50.5" stroke="#94a3b8" strokeWidth="1.6" strokeLinecap="round" />
      <circle cx="36" cy="50.5" r="2" fill={p.ringStart} />
    </svg>
  );
}
