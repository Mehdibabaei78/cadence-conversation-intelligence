import React, { useEffect, useRef, useState } from 'react';
import { Mic, Play, Radio, Square, Sparkles, CheckCircle2 } from 'lucide-react';
import { api, formatTimecode } from '../../lib/api';
import {
  getSpeakerColor,
  type ActionItem,
  type LibrarySampleDTO,
  type SegmentDTO,
  type SpeakerStat,
} from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface RealtimeStudioProps {
  librarySamples: LibrarySampleDTO[];
  onSessionSaved: (meetingId: string) => void;
  lang: Lang;
}

export const RealtimeStudio: React.FC<RealtimeStudioProps> = ({
  librarySamples,
  onSessionSaved,
  lang,
}) => {
  const t = translations[lang];
  const [mode, setMode] = useState<'ami_sim' | 'mic'>('ami_sim');
  const [selectedSample, setSelectedSample] = useState<string>(librarySamples[0]?.sample_id || '');
  const [speed, setSpeed] = useState<number>(2);
  const [streaming, setStreaming] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>('Ready');
  const [partial, setPartial] = useState<{ text: string; speaker_id: string; rms: number } | null>(null);
  const [segments, setSegments] = useState<SegmentDTO[]>([]);
  const [speakerStats, setSpeakerStats] = useState<SpeakerStat[]>([]);
  const [activeSpeaker, setActiveSpeaker] = useState<string>('');
  const [liveSummary, setLiveSummary] = useState<string>('');
  const [liveActions, setLiveActions] = useState<ActionItem[]>([]);
  const [savedMeetingId, setSavedMeetingId] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const feedEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!selectedSample && librarySamples.length > 0) {
      setSelectedSample(librarySamples[0].sample_id);
    }
  }, [librarySamples, selectedSample]);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [segments, partial]);

  const cleanupMic = () => {
    mediaStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    mediaStreamRef.current = null;
    audioCtxRef.current?.close().catch(() => {});
    audioCtxRef.current = null;
  };

  useEffect(() => {
    return () => {
      cleanupMic();
      wsRef.current?.close();
    };
  }, []);

  const downsampleTo16kPcm16 = (input: Float32Array, inRate: number): ArrayBuffer => {
    const ratio = inRate / 16000;
    const outLen = Math.floor(input.length / ratio);
    const out = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const sample = Math.max(-1, Math.min(1, input[Math.floor(i * ratio)]));
      out[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }
    return out.buffer;
  };

  const startStream = async () => {
    setSegments([]);
    setSpeakerStats([]);
    setPartial(null);
    setLiveSummary('');
    setLiveActions([]);
    setSavedMeetingId(null);

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/realtime`);
    wsRef.current = ws;

    ws.onopen = async () => {
      setStreaming(true);
      setStatusMsg(mode === 'ami_sim' ? `Streaming ${selectedSample} (${speed}x)...` : 'Listening to microphone...');
      ws.send(
        JSON.stringify({
          type: 'start',
          mode,
          ami_meeting_id: mode === 'ami_sim' ? selectedSample : null,
          asr_model: 'base',
          speed,
        })
      );

      if (mode === 'mic') {
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          mediaStreamRef.current = stream;
          const ctx = new AudioContext();
          audioCtxRef.current = ctx;
          const src = ctx.createMediaStreamSource(stream);
          const proc = ctx.createScriptProcessor(4096, 1, 1);
          proc.onaudioprocess = (ev) => {
            if (ws.readyState === WebSocket.OPEN) {
              const pcm = downsampleTo16kPcm16(ev.inputBuffer.getChannelData(0), ctx.sampleRate);
              ws.send(pcm);
            }
          };
          src.connect(proc);
          proc.connect(ctx.destination);
        } catch (err) {
          setStatusMsg(`Microphone error: ${(err as Error).message}`);
          ws.close();
          setStreaming(false);
        }
      }
    };

    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      if (data.type === 'partial_transcript') {
        setPartial({ text: data.text, speaker_id: data.speaker_id, rms: data.rms_level });
        setActiveSpeaker(data.speaker_id);
      } else if (data.type === 'committed_segment') {
        setSegments((prev) => [...prev, data.segment]);
        setPartial(null);
      } else if (data.type === 'speaker_stats') {
        setSpeakerStats(data.speakers || []);
        setActiveSpeaker(data.active_speaker || '');
      } else if (data.type === 'live_intelligence') {
        setLiveSummary(data.summary || '');
        setLiveActions(data.action_items || []);
      } else if (data.type === 'session_saved') {
        setSavedMeetingId(data.meeting_id);
        setStreaming(false);
        setStatusMsg('Stream completed & saved to Meeting Workspace.');
        cleanupMic();
      } else if (data.type === 'error') {
        setStatusMsg(`Error: ${data.message}`);
        setStreaming(false);
        cleanupMic();
      }
    };

    ws.onclose = () => {
      setStreaming(false);
      cleanupMic();
    };
  };

  const stopStream = () => {
    cleanupMic();
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'stop' }));
      setStatusMsg('Finalizing and saving session...');
    } else {
      setStreaming(false);
    }
  };

  const speakerOrder = speakerStats.map((s) => s.speaker_id);

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-[#111827]">{t.realtimeTitle}</h1>
          <p className="text-sm text-[#4B5563]">{t.realtimeDesc}</p>
        </div>

        <div className="flex items-center gap-2">
          {savedMeetingId && (
            <button
              onClick={() => onSessionSaved(savedMeetingId)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#ECFDF5] border border-[#A7F3D0] text-[#065F46] text-xs font-semibold cursor-pointer"
            >
              <CheckCircle2 className="h-4 w-4" />
              Open Saved Session
            </button>
          )}
          {!streaming ? (
            <button
              onClick={startStream}
              disabled={mode === 'ami_sim' && !selectedSample}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-50 text-white text-sm font-semibold cursor-pointer"
            >
              <Play className="h-4 w-4" />
              {t.startStream}
            </button>
          ) : (
            <button
              onClick={stopStream}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#DC2626] hover:bg-[#B91C1C] text-white text-sm font-semibold cursor-pointer"
            >
              <Square className="h-4 w-4" />
              {t.stopStream}
            </button>
          )}
        </div>
      </div>

      {/* Mode & Source Controls */}
      <div className="bg-white border border-[#E2E6EE] rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <button
            onClick={() => !streaming && setMode('ami_sim')}
            className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
              mode === 'ami_sim'
                ? 'bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]'
                : 'bg-[#F3F4F6] text-[#4B5563]'
            }`}
          >
            <Radio className="h-3.5 w-3.5" />
            {t.modeAmiSim}
          </button>
          <button
            onClick={() => !streaming && setMode('mic')}
            className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
              mode === 'mic'
                ? 'bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]'
                : 'bg-[#F3F4F6] text-[#4B5563]'
            }`}
          >
            <Mic className="h-3.5 w-3.5" />
            {t.modeMic}
          </button>
        </div>

        {mode === 'ami_sim' && (
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={selectedSample}
              disabled={streaming}
              onChange={(e) => setSelectedSample(e.target.value)}
              className="px-3 py-1.5 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            >
              {librarySamples.length === 0 && <option value="">No audio samples cached yet</option>}
              {librarySamples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  {s.title} ({s.duration_sec.toFixed(0)}s, {s.speaker_count} spk)
                </option>
              ))}
            </select>

            <div className="flex items-center gap-1 text-xs">
              <span className="text-[#4B5563]">Speed:</span>
              {[1, 2, 4].map((sp) => (
                <button
                  key={sp}
                  disabled={streaming}
                  onClick={() => setSpeed(sp)}
                  className={`font-mono-tech px-2 py-1 rounded cursor-pointer ${
                    speed === sp ? 'bg-[#111827] text-white' : 'bg-[#F3F4F6] text-[#4B5563]'
                  }`}
                >
                  {sp}x
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="flex items-center gap-2 text-xs">
          {streaming && <span className="h-2.5 w-2.5 rounded-full bg-[#DC2626] animate-pulse" />}
          <span className="font-mono-tech text-[#4B5563]">{statusMsg}</span>
        </div>
      </div>

      {/* Live Stream Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Live Captions */}
        <div className="lg:col-span-2 bg-white border border-[#E2E6EE] rounded-xl flex flex-col h-[520px]">
          <div className="px-4 py-3 border-b border-[#E2E6EE] flex items-center justify-between">
            <span className="font-display font-semibold text-sm">{t.liveCaptions}</span>
            {activeSpeaker && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-0.5 rounded-full bg-[#F7F8FA] border border-[#E2E6EE]">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: getSpeakerColor(activeSpeaker, speakerOrder) }}
                />
                Active: {activeSpeaker}
              </span>
            )}
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-2.5" dir="ltr">
            {segments.length === 0 && !partial && (
              <div className="text-center py-20 text-sm text-[#6B7280]">
                Press "{t.startStream}" to observe live incremental ASR + online speaker clustering.
              </div>
            )}

            {segments.map((seg) => (
              <div key={seg.id} className="p-3 rounded-lg bg-[#F7F8FA] border border-[#E2E6EE]">
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[#111827]">
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: getSpeakerColor(seg.speaker_id, speakerOrder) }}
                    />
                    {seg.speaker_name}
                  </span>
                  <span className="font-mono-tech text-[11px] text-[#4B5563]">
                    {formatTimecode(seg.start_time)} – {formatTimecode(seg.end_time)}
                  </span>
                </div>
                <p className="text-sm text-[#1F2937]">{seg.text}</p>
              </div>
            ))}

            {partial && (
              <div className="p-3 rounded-lg bg-[#EFF6FF]/60 border border-dashed border-[#93C5FD]">
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-semibold text-[#1D4ED8]">{partial.speaker_id} (live)</span>
                  <div className="w-20 h-1.5 bg-[#DBEAFE] rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#1D4ED8] transition-all"
                      style={{ width: `${Math.round(partial.rms * 100)}%` }}
                    />
                  </div>
                </div>
                <p className="text-sm italic text-[#1E3A8A]">{partial.text}...</p>
              </div>
            )}
            <div ref={feedEndRef} />
          </div>
        </div>

        {/* Rolling Speaker & Intelligence Column */}
        <div className="space-y-4">
          <div className="bg-white border border-[#E2E6EE] rounded-xl p-4 space-y-3">
            <h3 className="font-display font-semibold text-sm">Live Speaker Diarization</h3>
            {speakerStats.length === 0 ? (
              <p className="text-xs text-[#6B7280]">Waiting for speaker turns...</p>
            ) : (
              <div className="space-y-2" dir="ltr">
                {speakerStats.map((st) => (
                  <div key={st.speaker_id} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-medium">{st.speaker_name}</span>
                      <span className="font-mono-tech text-[#4B5563]">
                        {st.talk_ratio_pct}% ({st.turn_count} turns)
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-[#E5E7EB] overflow-hidden">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${st.talk_ratio_pct}%`,
                          backgroundColor: getSpeakerColor(st.speaker_id, speakerOrder),
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="bg-white border border-[#E2E6EE] rounded-xl p-4 space-y-3">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#1D4ED8]" />
              <h3 className="font-display font-semibold text-sm">{t.liveSummary}</h3>
            </div>
            <p className="text-xs leading-relaxed text-[#374151]" dir="ltr">
              {liveSummary || 'Rolling summary updates automatically as utterances are committed.'}
            </p>
            {liveActions.length > 0 && (
              <div className="pt-2 border-t border-[#E2E6EE] space-y-1.5" dir="ltr">
                <div className="text-[11px] font-semibold text-[#111827]">Detected Action Items</div>
                {liveActions.slice(0, 4).map((a, i) => (
                  <div key={i} className="text-xs p-2 rounded bg-[#FFFBEB] border border-[#FDE68A]">
                    <span className="font-semibold">{a.assignee}:</span> {a.task}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
