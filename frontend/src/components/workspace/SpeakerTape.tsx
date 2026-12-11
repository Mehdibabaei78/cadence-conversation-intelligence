import React, { memo, useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, Volume2 } from 'lucide-react';
import { formatTimecode } from '../../lib/api';
import { getSpeakerColor, type SegmentDTO, type SpeakerStat } from '../../types';

interface SpeakerTapeProps {
  audioUrl: string;
  durationSec: number;
  waveformPeaks: number[];
  segments: SegmentDTO[];
  speakerStats: SpeakerStat[];
  currentTime: number;
  onTimeUpdate: (t: number) => void;
  seekRequest: number | null;
}

const StaticWaveformAndTracks = memo<{
  bars: number[];
  effectiveDuration: number;
  segments: SegmentDTO[];
  speakerOrder: string[];
}>(({ bars, effectiveDuration, segments, speakerOrder }) => {
  const barColors = useMemo(() => {
    return bars.map((_, idx) => {
      const barTime = (idx / bars.length) * effectiveDuration;
      const seg = segments.find((s) => barTime >= s.start_time && barTime <= s.end_time);
      return seg ? getSpeakerColor(seg.speaker_id, speakerOrder) : '#94A3B8';
    });
  }, [bars, effectiveDuration, segments, speakerOrder]);

  return (
    <>
      <div className="h-14 flex items-center gap-[2px]">
        {bars.map((peak, idx) => (
          <div
            key={idx}
            className="flex-1 rounded-full"
            style={{
              height: `${Math.max(12, Math.round(peak * 100))}%`,
              backgroundColor: barColors[idx],
              opacity: 0.58,
            }}
          />
        ))}
      </div>

      {speakerOrder.length > 0 && (
        <div className="mt-2 pt-2 border-t border-[#E2E6EE] space-y-1">
          {speakerOrder.slice(0, 6).map((sid) => {
            const color = getSpeakerColor(sid, speakerOrder);
            const spkSegs = segments.filter((s) => s.speaker_id === sid);
            return (
              <div key={sid} className="relative h-2.5 w-full rounded-sm bg-[#EDF0F5]">
                {spkSegs.map((seg) => {
                  const left = (seg.start_time / effectiveDuration) * 100;
                  const width = Math.max(0.4, ((seg.end_time - seg.start_time) / effectiveDuration) * 100);
                  return (
                    <div
                      key={seg.id}
                      className="absolute top-0 bottom-0 rounded-xs"
                      style={{
                        left: `${left}%`,
                        width: `${Math.min(100 - left, width)}%`,
                        backgroundColor: color,
                        opacity: 0.88,
                      }}
                    />
                  );
                })}
              </div>
            );
          })}
        </div>
      )}
    </>
  );
});

export const SpeakerTape: React.FC<SpeakerTapeProps> = ({
  audioUrl,
  durationSec,
  waveformPeaks,
  segments,
  speakerStats,
  currentTime,
  onTimeUpdate,
  seekRequest,
}) => {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [hoverInfo, setHoverInfo] = useState<{ x: number; time: number; speaker?: string } | null>(null);

  const speakerOrder = useMemo(() => {
    const ids = speakerStats.map((s) => s.speaker_id);
    for (const seg of segments) {
      if (!ids.includes(seg.speaker_id)) ids.push(seg.speaker_id);
    }
    return ids;
  }, [speakerStats, segments]);

  useEffect(() => {
    if (seekRequest !== null && audioRef.current) {
      audioRef.current.currentTime = seekRequest;
      onTimeUpdate(seekRequest);
      if (audioRef.current.paused) {
        audioRef.current.play().then(() => setPlaying(true)).catch(() => {});
      }
    }
  }, [seekRequest]);

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().then(() => setPlaying(true)).catch(() => {});
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  const cycleRate = () => {
    const rates = [1, 1.25, 1.5, 2];
    const next = rates[(rates.indexOf(rate) + 1) % rates.length];
    setRate(next);
    if (audioRef.current) audioRef.current.playbackRate = next;
  };

  const effectiveDuration = Math.max(durationSec, 0.1);
  const progressPct = Math.min(100, Math.max(0, (currentTime / effectiveDuration) * 100));

  const handleScrub = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!trackRef.current || !audioRef.current) return;
    const rect = trackRef.current.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const target = ratio * effectiveDuration;
    audioRef.current.currentTime = target;
    onTimeUpdate(target);
  };

  const handleHover = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!trackRef.current) return;
    const rect = trackRef.current.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const t = ratio * effectiveDuration;
    const active = segments.find((s) => t >= s.start_time && t <= s.end_time);
    setHoverInfo({ x: e.clientX - rect.left, time: t, speaker: active?.speaker_name });
  };

  const bars = useMemo(
    () => (waveformPeaks.length > 0 ? waveformPeaks : Array.from({ length: 120 }, () => 0.15)),
    [waveformPeaks]
  );

  return (
    <div className="bg-white border border-[#E2E6EE] rounded-2xl p-4 space-y-3 shadow-2xs" dir="ltr">
      <audio
        ref={audioRef}
        src={audioUrl}
        onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
        onEnded={() => setPlaying(false)}
        onPause={() => setPlaying(false)}
        onPlay={() => setPlaying(true)}
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            onClick={togglePlay}
            className="h-9 w-9 rounded-full bg-[#1D4ED8] hover:bg-[#1E40AF] text-white flex items-center justify-center transition-colors cursor-pointer"
            aria-label={playing ? 'Pause' : 'Play'}
          >
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 ms-0.5" />}
          </button>

          <div className="font-mono-tech text-xs text-[#111827]">
            <span className="font-semibold">{formatTimecode(currentTime)}</span>
            <span className="text-[#9CA3AF] mx-1">/</span>
            <span className="text-[#4B5563]">{formatTimecode(effectiveDuration)}</span>
          </div>

          <button
            onClick={cycleRate}
            className="font-mono-tech text-xs px-2 py-1 rounded-md border border-[#E2E6EE] bg-[#F7F8FA] hover:bg-[#EEF2F6] text-[#111827] cursor-pointer"
          >
            {rate}x
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {speakerOrder.map((sid) => {
            const stat = speakerStats.find((s) => s.speaker_id === sid);
            const label = stat?.speaker_name || sid;
            const color = getSpeakerColor(sid, speakerOrder);
            return (
              <span
                key={sid}
                className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-[#F7F8FA] border border-[#E2E6EE]"
              >
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: color }} />
                <span>{label}</span>
                {stat && <span className="font-mono-tech text-[#4B5563]">{stat.talk_ratio_pct}%</span>}
              </span>
            );
          })}
          {speakerOrder.length === 0 && (
            <span className="inline-flex items-center gap-1 text-xs text-[#4B5563]">
              <Volume2 className="h-3.5 w-3.5" /> Audio Player
            </span>
          )}
        </div>
      </div>

      <div
        ref={trackRef}
        onClick={handleScrub}
        onMouseMove={handleHover}
        onMouseLeave={() => setHoverInfo(null)}
        className="relative rounded-xl bg-[#F7F8FA] border border-[#E2E6EE] p-2.5 cursor-pointer select-none overflow-hidden"
      >
        <StaticWaveformAndTracks
          bars={bars}
          effectiveDuration={effectiveDuration}
          segments={segments}
          speakerOrder={speakerOrder}
        />

        {/* Played overlay */}
        <div
          className="absolute top-0 bottom-0 left-0 bg-[#1D4ED8]/8 pointer-events-none"
          style={{ width: `${progressPct}%` }}
        />

        {/* Playhead Needle */}
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-[#DC2626] pointer-events-none"
          style={{ left: `${progressPct}%` }}
        >
          <div className="h-2.5 w-2.5 -ms-[4px] bg-[#DC2626] rounded-full" />
        </div>

        {hoverInfo && (
          <div
            className="absolute top-1.5 px-2 py-0.5 rounded bg-[#111827] text-white font-mono-tech text-[10px] pointer-events-none shadow-sm -translate-x-1/2"
            style={{ left: `${hoverInfo.x}px` }}
          >
            {formatTimecode(hoverInfo.time)}
            {hoverInfo.speaker ? ` · ${hoverInfo.speaker}` : ''}
          </div>
        )}
      </div>
    </div>
  );
};
