import { useId } from 'react';

interface ForgeLogoProps {
  className?: string;
  size?: number;
}

export function ForgeLogo({ className = '', size = 36 }: ForgeLogoProps) {
  const uid = useId().replace(/:/g, '');
  const borderId = `llf-border-${uid}`;
  const bgId = `llf-bg-${uid}`;
  const coreId = `llf-core-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Low-Level Forge logo"
    >
      <defs>
        <linearGradient id={borderId} x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#34d399" />
          <stop offset="52%" stopColor="#22d3ee" />
          <stop offset="100%" stopColor="#a78bfa" />
        </linearGradient>
        <linearGradient id={bgId} x1="10" y1="8" x2="54" y2="56" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0f172a" />
          <stop offset="100%" stopColor="#060912" />
        </linearGradient>
        <linearGradient id={coreId} x1="18" y1="18" x2="46" y2="46" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#10b981" />
          <stop offset="55%" stopColor="#06b6d4" />
          <stop offset="100%" stopColor="#8b5cf6" />
        </linearGradient>
      </defs>

      {/* Die pin contacts */}
      <g stroke={`url(#${borderId})`} strokeWidth="2" strokeLinecap="round" opacity="0.72">
        <line x1="22" y1="4" x2="22" y2="9" />
        <line x1="32" y1="4" x2="32" y2="9" />
        <line x1="42" y1="4" x2="42" y2="9" />
        <line x1="22" y1="55" x2="22" y2="60" />
        <line x1="32" y1="55" x2="32" y2="60" />
        <line x1="42" y1="55" x2="42" y2="60" />
        <line x1="4" y1="22" x2="9" y2="22" />
        <line x1="4" y1="32" x2="9" y2="32" />
        <line x1="4" y1="42" x2="9" y2="42" />
        <line x1="55" y1="22" x2="60" y2="22" />
        <line x1="55" y1="32" x2="60" y2="32" />
        <line x1="55" y1="42" x2="60" y2="42" />
      </g>

      {/* Chamfered GPU Die Package */}
      <path
        d="M16 10H48L54 16V48L48 54H16L10 48V16L16 10Z"
        fill={`url(#${bgId})`}
        stroke={`url(#${borderId})`}
        strokeWidth="2.2"
      />

      {/* Inner Silicon Die */}
      <path
        d="M20 15H44L49 20V44L44 49H20L15 44V20L20 15Z"
        stroke="#1e293b"
        strokeWidth="1.2"
        fill="#090f1d"
      />

      {/* Forged "F" Anvil Monogram */}
      <path
        d="M21 22H43L40 27H26V31H37L34.5 36H26V44H21V22Z"
        fill={`url(#${coreId})`}
      />

      {/* Warp / Tensor Micro-Tiles */}
      <rect x="36" y="37" width="4.5" height="4.5" rx="1" fill="#34d399" />
      <rect x="42" y="37" width="3.5" height="4.5" rx="1" fill="#22d3ee" opacity="0.88" />
      <rect x="36" y="42.5" width="4.5" height="2.5" rx="0.8" fill="#a78bfa" opacity="0.9" />
    </svg>
  );
}
