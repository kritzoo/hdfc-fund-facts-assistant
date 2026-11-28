// Local inline SVG icons. No external icon font, image host or tracking pixel.
// Every glyph is decorative: nearby text or an aria-label carries the meaning.

const GLYPHS = {
  search: <><circle cx="11" cy="11" r="7" /><path d="m20 20-3.2-3.2" /></>,
  close: <><path d="M18 6 6 18" /><path d="M6 6 18 18" /></>,
  arrow: <><path d="M5 12h14" /><path d="m13 6 6 6-6 6" /></>,
  shield: <><path d="M12 3 5 6v5c0 4.3 2.9 7.7 7 9 4.1-1.3 7-4.7 7-9V6l-7-3Z" /><path d="m9 12 2.2 2.2L15.5 10" /></>,
  lock: <><rect x="5" y="10.5" width="14" height="9" rx="2" /><path d="M8 10.5V8a4 4 0 0 1 8 0v2.5" /></>,
  check: <path d="m5 12 4.5 4.5L19 7" />,
  checkCircle: <><circle cx="12" cy="12" r="9" /><path d="m8 12 2.6 2.6L16.2 9" /></>,
  document: <><path d="M6 3h8l4 4v14H6z" /><path d="M14 3v5h4" /><path d="M9 12h6M9 16h6" /></>,
  external: <><path d="M14 4h6v6" /><path d="M20 4l-8 8" /><path d="M18 13v5a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h5" /></>,
  copy: <><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M15 9V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h3" /></>,
  refresh: <><path d="M20 11a8 8 0 1 0-2.4 6" /><path d="M20 5v6h-6" /></>,
  hub: <><circle cx="12" cy="5" r="2" /><circle cx="5" cy="18" r="2" /><circle cx="19" cy="18" r="2" /><path d="M12 7v4M6.4 16.6 10.6 12M17.6 16.6 13.4 12" /></>,
  chevron: <path d="m6 9 6 6 6-6" />,
  alert: <><path d="M12 3 2.5 20h19L12 3Z" /><path d="M12 9v5" /><path d="M12 17.2v.1" /></>,
  searchOff: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m20 20-3.4-3.4" /><path d="m8 8 5.6 5.6M13.6 8 8 13.6" /></>,
  cloudOff: <><path d="M6.5 18A4.5 4.5 0 0 1 6 9a6 6 0 0 1 10.6-1.8" /><path d="M18.5 18H18a4 4 0 0 1-.8-7.9" /><path d="M3 3l18 18" /></>,
  emblem: <><path d="M12 3 4.5 7v5.2c0 4.3 3 7.6 7.5 8.8 4.5-1.2 7.5-4.5 7.5-8.8V7L12 3Z" /><path d="m8.5 13.2 2.4 2.4 4.7-5.2" /></>,
}

export default function Icon({ name, size = 20, className = '' }) {
  const glyph = GLYPHS[name] || GLYPHS.emblem
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {glyph}
    </svg>
  )
}
