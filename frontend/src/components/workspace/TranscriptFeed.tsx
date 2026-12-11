import React, { useMemo, useState } from 'react';
import { Check, Edit3, Search, X } from 'lucide-react';
import { formatTimecode } from '../../lib/api';
import { getSpeakerColor, type SegmentDTO, type SpeakerStat } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface TranscriptFeedProps {
  segments: SegmentDTO[];
  speakerStats: SpeakerStat[];
  currentTime: number;
  onSeek: (t: number) => void;
  onRenameSpeaker: (speakerId: string, newName: string) => Promise<void>;
  lang: Lang;
}

export const TranscriptFeed: React.FC<TranscriptFeedProps> = ({
  segments,
  speakerStats,
  currentTime,
  onSeek,
  onRenameSpeaker,
  lang,
}) => {
  const t = translations[lang];
  const [query, setQuery] = useState('');
  const [speakerFilter, setSpeakerFilter] = useState<string>('ALL');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');

  const speakerOrder = useMemo(() => {
    const ids = speakerStats.map((s) => s.speaker_id);
    for (const seg of segments) {
      if (!ids.includes(seg.speaker_id)) ids.push(seg.speaker_id);
    }
    return ids;
  }, [speakerStats, segments]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return segments.filter((seg) => {
      if (speakerFilter !== 'ALL' && seg.speaker_id !== speakerFilter) return false;
      if (!q) return true;
      return (
        seg.text.toLowerCase().includes(q) ||
        seg.speaker_name.toLowerCase().includes(q)
      );
    });
  }, [segments, speakerFilter, query]);

  const submitRename = async (sid: string) => {
    if (!draftName.trim()) {
      setEditingId(null);
      return;
    }
    await onRenameSpeaker(sid, draftName.trim());
    setEditingId(null);
  };

  return (
    <div className="bg-white border border-[#E2E6EE] rounded-xl flex flex-col h-[560px]">
      {/* Filter Toolbar */}
      <div className="p-3 border-b border-[#E2E6EE] space-y-2.5">
        <div className="relative">
          <Search className="h-4 w-4 text-[#9CA3AF] absolute start-3 top-1/2 -translate-y-1/2" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t.searchTranscript}
            className="w-full ps-9 pe-3 py-1.5 text-sm bg-[#F7F8FA] border border-[#E2E6EE] rounded-lg focus:outline-none focus:border-[#1D4ED8]"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setSpeakerFilter('ALL')}
            className={`px-2.5 py-1 rounded-md text-xs font-medium cursor-pointer ${
              speakerFilter === 'ALL'
                ? 'bg-[#111827] text-white'
                : 'bg-[#F3F4F6] text-[#4B5563] hover:bg-[#E5E7EB]'
            }`}
          >
            {t.allSpeakers} ({segments.length})
          </button>

          {speakerOrder.map((sid) => {
            const st = speakerStats.find((s) => s.speaker_id === sid);
            const label = st?.speaker_name || sid;
            const color = getSpeakerColor(sid, speakerOrder);
            const active = speakerFilter === sid;

            if (editingId === sid) {
              return (
                <div key={sid} className="inline-flex items-center gap-1 bg-[#F7F8FA] border border-[#1D4ED8] rounded-md px-1.5 py-0.5">
                  <input
                    autoFocus
                    value={draftName}
                    onChange={(e) => setDraftName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') submitRename(sid);
                      if (e.key === 'Escape') setEditingId(null);
                    }}
                    className="w-24 text-xs bg-transparent focus:outline-none"
                  />
                  <button onClick={() => submitRename(sid)} className="text-[#0F766E] cursor-pointer">
                    <Check className="h-3.5 w-3.5" />
                  </button>
                  <button onClick={() => setEditingId(null)} className="text-[#6B7280] cursor-pointer">
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            }

            return (
              <div key={sid} className="inline-flex items-center rounded-md overflow-hidden border border-[#E2E6EE]">
                <button
                  onClick={() => setSpeakerFilter(active ? 'ALL' : sid)}
                  className={`inline-flex items-center gap-1.5 px-2 py-1 text-xs font-medium cursor-pointer ${
                    active ? 'bg-[#EFF6FF] text-[#1D4ED8]' : 'bg-white text-[#374151] hover:bg-[#F9FAFB]'
                  }`}
                >
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: color }} />
                  <span>{label}</span>
                </button>
                <button
                  onClick={() => {
                    setEditingId(sid);
                    setDraftName(label);
                  }}
                  title={t.renameSpeaker}
                  className="px-1.5 py-1 bg-[#F9FAFB] hover:bg-[#E5E7EB] text-[#6B7280] cursor-pointer border-s border-[#E2E6EE]"
                >
                  <Edit3 className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>
      </div>

      {/* Transcript Turns */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2" dir="ltr">
        {filtered.length === 0 && (
          <div className="text-center py-12 text-sm text-[#6B7280]">
            No transcript turns available yet.
          </div>
        )}
        {filtered.map((seg) => {
          const isCurrent = currentTime >= seg.start_time && currentTime <= seg.end_time;
          const color = getSpeakerColor(seg.speaker_id, speakerOrder);
          return (
            <div
              key={seg.id}
              onClick={() => onSeek(seg.start_time)}
              className={`group rounded-lg p-3 border transition-colors cursor-pointer ${
                isCurrent
                  ? 'bg-[#EFF6FF]/70 border-[#93C5FD]'
                  : 'bg-[#F7F8FA]/60 border-transparent hover:border-[#E2E6EE] hover:bg-white'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <div className="flex items-center gap-2">
                  <span
                    className="h-2.5 w-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: color }}
                  />
                  <span className="text-xs font-semibold text-[#111827]">{seg.speaker_name}</span>
                </div>
                <div className="flex items-center gap-2 font-mono-tech text-[11px] text-[#4B5563]">
                  <span>
                    {formatTimecode(seg.start_time)} – {formatTimecode(seg.end_time)}
                  </span>
                  <span className="opacity-0 group-hover:opacity-100 text-[#1D4ED8] transition-opacity">
                    {Math.round(seg.confidence * 100)}%
                  </span>
                </div>
              </div>
              <p className="text-sm leading-relaxed text-[#1F2937]">{seg.text}</p>
            </div>
          );
        })}
      </div>
    </div>
  );
};
