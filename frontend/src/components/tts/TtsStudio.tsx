import React, { useEffect, useState } from 'react';
import { Download, Loader2, Mic2, Trash2, Users, Volume2 } from 'lucide-react';
import { api } from '../../lib/api';
import type { MeetingSummaryDTO, TtsArtifactDTO, VoiceInfo } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface TtsStudioProps {
  meetings: MeetingSummaryDTO[];
  lang: Lang;
  onArtifactChange: () => void;
}

export const TtsStudio: React.FC<TtsStudioProps> = ({ meetings, lang, onArtifactChange }) => {
  const t = translations[lang];
  const [tab, setTab] = useState<'briefing' | 'dialogue' | 'custom'>('briefing');
  const [voices, setVoices] = useState<VoiceInfo[]>([]);
  const [artifacts, setArtifacts] = useState<TtsArtifactDTO[]>([]);
  const [selectedMeeting, setSelectedMeeting] = useState<string>(meetings[0]?.id || '');
  const [engine, setEngine] = useState<'kokoro' | 'edge'>('kokoro');
  const [voice, setVoice] = useState<string>('af_heart');
  const [speed, setSpeed] = useState<number>(1.0);
  const [customText, setCustomText] = useState<string>(
    'Welcome to Cadence Conversation Intelligence. All action items and speaker insights from the AMI meeting have been synthesized.'
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    try {
      const [v, a] = await Promise.all([api.listVoices(), api.listTtsArtifacts()]);
      setVoices(v);
      setArtifacts(a);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  useEffect(() => {
    if (!selectedMeeting && meetings.length > 0) setSelectedMeeting(meetings[0].id);
  }, [meetings, selectedMeeting]);

  const filteredVoices = voices.filter((v) => v.engine === engine);

  useEffect(() => {
    if (filteredVoices.length > 0 && !filteredVoices.some((v) => v.id === voice)) {
      setVoice(filteredVoices[0].id);
    }
  }, [engine, voices]);

  const handleSynthesize = async () => {
    setBusy(true);
    setError(null);
    try {
      if (tab === 'briefing') {
        if (!selectedMeeting) throw new Error('Select a meeting first.');
        await api.createBriefingTts(selectedMeeting, { engine, voice, speed });
      } else if (tab === 'dialogue') {
        if (!selectedMeeting) throw new Error('Select a meeting first.');
        await api.createDialogueTts(selectedMeeting, { engine, speed, max_turns: 14 });
      } else {
        await api.synthesizeCustomTts({ text: customText, engine, voice, speed });
      }
      await loadData();
      onArtifactChange();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string) => {
    await api.deleteTtsArtifact(id);
    await loadData();
    onArtifactChange();
  };

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-5">
      <div>
        <h1 className="font-display text-2xl font-bold text-[#111827]">{t.ttsTitle}</h1>
        <p className="text-sm text-[#4B5563]">{t.ttsDesc}</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-5">
        {/* Generator Controls */}
        <div className="lg:col-span-2 bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-4">
          <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#F7F8FA] border border-[#E2E6EE]">
            {[
              { id: 'briefing', label: t.tabBriefing, icon: <Volume2 className="h-3.5 w-3.5" /> },
              { id: 'dialogue', label: t.tabDialogue, icon: <Users className="h-3.5 w-3.5" /> },
              { id: 'custom', label: t.tabCustom, icon: <Mic2 className="h-3.5 w-3.5" /> },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => setTab(item.id as 'briefing' | 'dialogue' | 'custom')}
                className={`flex items-center justify-center gap-1 py-1.5 px-2 rounded-md text-xs font-medium cursor-pointer ${
                  tab === item.id ? 'bg-white text-[#1D4ED8] shadow-2xs' : 'text-[#4B5563]'
                }`}
              >
                {item.icon}
                <span className="truncate">{item.label}</span>
              </button>
            ))}
          </div>

          {tab !== 'custom' && (
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[#111827]">Source Meeting</label>
              <select
                value={selectedMeeting}
                onChange={(e) => setSelectedMeeting(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
              >
                {meetings.length === 0 && <option value="">No meetings available</option>}
                {meetings.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.title} ({m.duration_sec.toFixed(0)}s)
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[#111827]">TTS Engine</label>
              <select
                value={engine}
                onChange={(e) => setEngine(e.target.value as 'kokoro' | 'edge')}
                className="w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
              >
                <option value="kokoro">Kokoro ONNX (Local Neural)</option>
                <option value="edge">Edge Neural (EN / فارسی)</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[#111827]">Speed ({speed.toFixed(2)}x)</label>
              <input
                type="range"
                min={0.7}
                max={1.4}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(parseFloat(e.target.value))}
                className="w-full mt-2 accent-[#1D4ED8]"
              />
            </div>
          </div>

          {tab !== 'dialogue' && (
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[#111827]">Voice</label>
              <select
                value={voice}
                onChange={(e) => setVoice(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
              >
                {filteredVoices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name} — {v.description}
                  </option>
                ))}
              </select>
            </div>
          )}

          {tab === 'custom' && (
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[#111827]">Script / Text</label>
              <textarea
                rows={4}
                value={customText}
                onChange={(e) => setCustomText(e.target.value)}
                className="w-full p-3 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA] focus:outline-none focus:border-[#1D4ED8]"
              />
            </div>
          )}

          {error && (
            <div className="text-xs p-2.5 rounded-lg bg-[#FEF2F2] text-[#B91C1C] border border-[#FECACA]">
              {error}
            </div>
          )}

          <button
            onClick={handleSynthesize}
            disabled={busy}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-60 text-white text-sm font-semibold cursor-pointer"
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Volume2 className="h-4 w-4" />}
            {t.synthesizeBtn}
          </button>
        </div>

        {/* Generated Audio Library */}
        <div className="lg:col-span-3 bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-3">
          <h3 className="font-display font-semibold text-base">
            Synthesized Audio Artifacts ({artifacts.length})
          </h3>
          {artifacts.length === 0 ? (
            <div className="py-12 text-center text-sm text-[#6B7280]">
              No synthesized audio yet. Generate a briefing, multi-speaker dialogue, or custom clip.
            </div>
          ) : (
            <div className="space-y-3" dir="ltr">
              {artifacts.map((art) => (
                <div
                  key={art.id}
                  className="p-3.5 rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]/70 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs">
                      <span className="px-2 py-0.5 rounded bg-[#EFF6FF] text-[#1D4ED8] font-semibold uppercase">
                        {art.mode}
                      </span>
                      <span className="font-mono-tech text-[#4B5563]">
                        {art.engine} · {art.voice} · {art.duration_sec.toFixed(1)}s
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <a
                        href={art.audio_url}
                        download
                        className="p-1.5 rounded hover:bg-[#E5E7EB] text-[#374151]"
                        title="Download WAV"
                      >
                        <Download className="h-3.5 w-3.5" />
                      </a>
                      <button
                        onClick={() => handleDelete(art.id)}
                        className="p-1.5 rounded hover:bg-[#FEE2E2] text-[#B91C1C] cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <p className="text-xs text-[#374151] line-clamp-2">{art.text_input}</p>
                  <audio controls src={art.audio_url} className="w-full h-9" />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
