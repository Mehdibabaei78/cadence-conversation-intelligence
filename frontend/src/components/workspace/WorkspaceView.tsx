import React, { useEffect, useState } from 'react';
import {
  BarChart2,
  ChevronDown,
  Download,
  FileAudio,
  FileText,
  Loader2,
  Play,
  Plus,
  Sparkles,
  Trash2,
  Users,
  Volume2,
} from 'lucide-react';
import { api, formatTimecode } from '../../lib/api';
import {
  getSpeakerColor,
  type LibrarySampleDTO,
  type MeetingDetailDTO,
  type MeetingSummaryDTO,
} from '../../types';
import { translations, type Lang } from '../../i18n/translations';
import { PipelineStepper } from './PipelineStepper';
import { SpeakerTape } from './SpeakerTape';
import { TranscriptFeed } from './TranscriptFeed';
import { IntelligencePanel } from '../intelligence/IntelligencePanel';
import { AddAudioModal } from './AddAudioModal';

interface WorkspaceViewProps {
  meetings: MeetingSummaryDTO[];
  selectedId: string | null;
  onSelectId: (id: string | null) => void;
  onRefreshMeetings: () => Promise<void>;
  librarySamples: LibrarySampleDTO[];
  onGoToLibrary: () => void;
  lang: Lang;
}

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  meetings,
  selectedId,
  onSelectId,
  onRefreshMeetings,
  librarySamples,
  onGoToLibrary,
  lang,
}) => {
  const t = translations[lang];
  const [detail, setDetail] = useState<MeetingDetailDTO | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [seekReq, setSeekReq] = useState<number | null>(null);
  const [activeSubTab, setActiveSubTab] = useState<'intel' | 'transcript' | 'speakers' | 'tts'>('intel');
  const [addOpen, setAddOpen] = useState(false);
  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const [ttsBusy, setTtsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDetail = async (id: string) => {
    try {
      setDetail(await api.getMeeting(id));
    } catch (err) {
      setError((err as Error).message);
    }
  };

  useEffect(() => {
    if (selectedId) {
      setCurrentTime(0);
      setSeekReq(null);
      loadDetail(selectedId);
    } else {
      setDetail(null);
    }
  }, [selectedId]);

  useEffect(() => {
    if (!detail || (detail.status !== 'running' && detail.status !== 'pending')) return;
    const timer = window.setInterval(async () => {
      const updated = await api.getMeeting(detail.id);
      setDetail(updated);
      if (updated.status === 'completed' || updated.status === 'failed') {
        await onRefreshMeetings();
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [detail?.id, detail?.status]);

  const handleRunPipeline = async () => {
    if (!detail) return;
    setError(null);
    setDetail(await api.runPipeline(detail.id, { generate_tts_briefing: false }));
  };

  const handleDelete = async (id: string) => {
    await api.deleteMeeting(id);
    await onRefreshMeetings();
    if (selectedId === id) onSelectId(null);
  };

  const handleRenameSpeaker = async (sid: string, newName: string) => {
    if (!detail) return;
    setDetail(await api.renameSpeaker(detail.id, sid, newName));
  };

  const handleSeek = (sec: number) => {
    setSeekReq(sec + Math.random() * 0.0001);
  };

  const handleGenerateTts = async (mode: 'briefing' | 'dialogue') => {
    if (!detail) return;
    setTtsBusy(true);
    setError(null);
    try {
      if (mode === 'briefing') {
        await api.createBriefingTts(detail.id, {});
      } else {
        await api.createDialogueTts(detail.id, { max_turns: 12 });
      }
      await loadDetail(detail.id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setTtsBusy(false);
    }
  };

  const speakerOrder = detail ? detail.speaker_stats.map((s) => s.speaker_id) : [];

  return (
    <div className="p-4 sm:p-6 max-w-[1440px] mx-auto space-y-4">
      {error && (
        <div className="p-3 rounded-xl bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#B91C1C]">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Clean Sessions Sidebar */}
        <aside className="xl:col-span-3 bg-white border border-[#E2E6EE] rounded-2xl p-3.5 space-y-3 h-fit xl:sticky xl:top-6">
          <button
            onClick={() => setAddOpen(true)}
            className="w-full py-2.5 px-4 rounded-xl bg-[#1D4ED8] hover:bg-[#1E40AF] text-white text-sm font-semibold flex items-center justify-center gap-2 shadow-xs transition-colors cursor-pointer"
          >
            <Plus className="h-4 w-4" />
            {t.addAudio}
          </button>

          <div className="flex items-center justify-between px-1 pt-1">
            <span className="text-xs font-semibold text-[#4B5563]">
              {t.sessionsTitle} ({meetings.length})
            </span>
          </div>

          <div className="space-y-2 max-h-[600px] overflow-y-auto pe-0.5">
            {meetings.length === 0 && (
              <div className="py-8 text-center text-xs text-[#6B7280]">{t.noMeetings}</div>
            )}
            {meetings.map((m) => {
              const active = m.id === selectedId;
              return (
                <div
                  key={m.id}
                  onClick={() => onSelectId(m.id)}
                  className={`group p-3 rounded-xl border transition-all cursor-pointer space-y-1.5 ${
                    active
                      ? 'bg-[#EFF6FF] border-[#93C5FD] shadow-2xs'
                      : 'bg-[#F7F8FA]/70 border-transparent hover:border-[#E2E6EE] hover:bg-white'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <FileAudio className={`h-4 w-4 shrink-0 ${active ? 'text-[#1D4ED8]' : 'text-[#6B7280]'}`} />
                      <span className="text-xs font-semibold text-[#111827] truncate">{m.title}</span>
                    </div>
                    <button
                      onClick={(ev) => {
                        ev.stopPropagation();
                        handleDelete(m.id);
                      }}
                      className="opacity-0 group-hover:opacity-100 text-[#9CA3AF] hover:text-[#DC2626] cursor-pointer"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-[#4B5563]">
                    <span className="font-mono-tech">
                      {formatTimecode(m.duration_sec)} · {m.speaker_count} spk
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                        m.status === 'completed'
                          ? 'bg-[#ECFDF5] text-[#065F46]'
                          : m.status === 'running'
                          ? 'bg-[#DBEAFE] text-[#1E40AF]'
                          : m.status === 'failed'
                          ? 'bg-[#FEF2F2] text-[#991B1B]'
                          : 'bg-[#E5E7EB] text-[#374151]'
                      }`}
                    >
                      {m.status}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </aside>

        {/* Main Workspace Stage */}
        <section className="xl:col-span-9 space-y-4">
          {!detail ? (
            /* Guided 3-Step Visual Welcome State */
            <div className="bg-white border border-[#E2E6EE] rounded-2xl p-8 space-y-6">
              <div className="text-center max-w-lg mx-auto space-y-2">
                <div className="h-12 w-12 rounded-2xl bg-[#EFF6FF] text-[#1D4ED8] flex items-center justify-center mx-auto">
                  <Sparkles className="h-6 w-6" />
                </div>
                <h2 className="font-display text-xl font-bold text-[#111827]">{t.appSubtitle}</h2>
                <p className="text-xs text-[#4B5563]">{t.guideStep1Desc}</p>
                <div className="pt-2 flex flex-wrap justify-center gap-2">
                  <button
                    onClick={() => setAddOpen(true)}
                    className="px-4 py-2 rounded-xl bg-[#1D4ED8] hover:bg-[#1E40AF] text-white text-xs font-semibold cursor-pointer"
                  >
                    + {t.addAudio}
                  </button>
                  <button
                    onClick={onGoToLibrary}
                    className="px-4 py-2 rounded-xl border border-[#E2E6EE] hover:bg-[#F3F4F6] text-xs font-semibold cursor-pointer"
                  >
                    {t.navLibrary}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
                {[
                  { title: t.guideStep1Title, desc: t.guideStep1Desc },
                  { title: t.guideStep2Title, desc: t.guideStep2Desc },
                  { title: t.guideStep3Title, desc: t.guideStep3Desc },
                ].map((step, i) => (
                  <div key={i} className="p-4 rounded-xl bg-[#F7F8FA] border border-[#E2E6EE] space-y-1.5">
                    <div className="text-xs font-bold text-[#111827]">{step.title}</div>
                    <p className="text-xs text-[#4B5563] leading-relaxed">{step.desc}</p>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <>
              {/* Crisp Header Bar */}
              <div className="bg-white border border-[#E2E6EE] rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-display font-bold text-lg text-[#111827] truncate">{detail.title}</h2>
                    <span className="text-[11px] font-mono-tech px-2 py-0.5 rounded-full bg-[#F3F4F6] text-[#374151] uppercase">
                      {detail.source} · {detail.language}
                    </span>
                  </div>
                  {detail.error_message && (
                    <div className="text-xs text-[#DC2626] mt-1">{detail.error_message}</div>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={handleRunPipeline}
                    disabled={detail.status === 'running'}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-60 text-white text-xs font-semibold cursor-pointer"
                  >
                    {detail.status === 'running' ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5" />
                    )}
                    {detail.status === 'running' ? t.rerunning : t.runPipeline}
                  </button>

                  {/* Single Clean Export Dropdown */}
                  <div className="relative">
                    <button
                      onClick={() => setExportMenuOpen((v) => !v)}
                      className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-[#E2E6EE] bg-[#F7F8FA] hover:bg-[#EEF2F6] text-xs font-semibold text-[#111827] cursor-pointer"
                    >
                      <Download className="h-3.5 w-3.5" />
                      {t.exportBtn}
                      <ChevronDown className="h-3.5 w-3.5" />
                    </button>
                    {exportMenuOpen && (
                      <div
                        onMouseLeave={() => setExportMenuOpen(false)}
                        className="absolute end-0 mt-1.5 w-40 bg-white border border-[#E2E6EE] rounded-xl shadow-lg py-1 z-30"
                      >
                        {(['json', 'markdown', 'srt', 'vtt', 'csv'] as const).map((fmt) => (
                          <a
                            key={fmt}
                            href={`/api/v1/meetings/${detail.id}/export/${fmt}`}
                            onClick={() => setExportMenuOpen(false)}
                            className="block px-3.5 py-2 text-xs font-mono-tech uppercase text-[#111827] hover:bg-[#EFF6FF] hover:text-[#1D4ED8]"
                          >
                            {fmt}
                          </a>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <PipelineStepper
                status={detail.status}
                currentStage={detail.current_stage}
                progressPct={detail.progress_pct}
                stageTimings={detail.stage_timings}
                hasTts={detail.tts_artifacts.length > 0}
                lang={lang}
              />

              <SpeakerTape
                audioUrl={detail.audio_url}
                durationSec={detail.duration_sec}
                waveformPeaks={detail.waveform_peaks}
                segments={detail.segments}
                speakerStats={detail.speaker_stats}
                currentTime={currentTime}
                onTimeUpdate={setCurrentTime}
                seekRequest={seekReq}
              />

              {/* Clean 4-Tab Detail Area */}
              <div className="bg-white border border-[#E2E6EE] rounded-2xl p-1.5 flex flex-wrap gap-1">
                {[
                  { id: 'intel', label: t.tabIntel, icon: <Sparkles className="h-3.5 w-3.5" /> },
                  { id: 'transcript', label: `${t.tabTranscript} (${detail.segments.length})`, icon: <FileText className="h-3.5 w-3.5" /> },
                  { id: 'speakers', label: `${t.tabSpeakers} (${detail.speaker_stats.length})`, icon: <BarChart2 className="h-3.5 w-3.5" /> },
                  { id: 'tts', label: t.tabSessionTts, icon: <Volume2 className="h-3.5 w-3.5" /> },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setActiveSubTab(tab.id as 'intel' | 'transcript' | 'speakers' | 'tts')}
                    className={`flex-1 min-w-[130px] flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl text-xs font-semibold transition-colors cursor-pointer ${
                      activeSubTab === tab.id
                        ? 'bg-[#111827] text-white'
                        : 'text-[#4B5563] hover:bg-[#F3F4F6] hover:text-[#111827]'
                    }`}
                  >
                    {tab.icon}
                    <span>{tab.label}</span>
                  </button>
                ))}
              </div>

              {activeSubTab === 'intel' && (
                <IntelligencePanel
                  intelligence={detail.intelligence}
                  intelligenceMeta={detail.intelligence_meta}
                  speakerStats={detail.speaker_stats}
                  onSeek={handleSeek}
                  lang={lang}
                />
              )}

              {activeSubTab === 'transcript' && (
                <TranscriptFeed
                  segments={detail.segments}
                  speakerStats={detail.speaker_stats}
                  currentTime={currentTime}
                  onSeek={handleSeek}
                  onRenameSpeaker={handleRenameSpeaker}
                  lang={lang}
                />
              )}

              {activeSubTab === 'speakers' && (
                <div className="bg-white border border-[#E2E6EE] rounded-2xl p-5 space-y-4">
                  <div className="flex items-center gap-2">
                    <Users className="h-4 w-4 text-[#1D4ED8]" />
                    <h3 className="font-display font-semibold text-base">{t.analytics}</h3>
                  </div>
                  {detail.speaker_stats.length === 0 ? (
                    <div className="text-xs text-[#6B7280] py-6 text-center">No speaker analytics yet.</div>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3" dir="ltr">
                      {detail.speaker_stats.map((st) => {
                        const color = getSpeakerColor(st.speaker_id, speakerOrder);
                        return (
                          <div key={st.speaker_id} className="p-4 rounded-xl border border-[#E2E6EE] bg-[#F7F8FA] space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="inline-flex items-center gap-2 text-sm font-bold text-[#111827]">
                                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
                                {st.speaker_name}
                              </span>
                              <span className="font-mono-tech text-xs font-semibold text-[#111827]">
                                {st.talk_ratio_pct}% ({st.talk_time_sec}s)
                              </span>
                            </div>
                            <div className="h-2 w-full rounded-full bg-[#E5E7EB] overflow-hidden">
                              <div className="h-full rounded-full" style={{ width: `${st.talk_ratio_pct}%`, backgroundColor: color }} />
                            </div>
                            <div className="font-mono-tech text-[11px] text-[#4B5563]">
                              {st.turn_count} turns · {st.word_count} words · {st.wpm} wpm · {st.overlap_count} overlaps
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {activeSubTab === 'tts' && (
                <div className="bg-white border border-[#E2E6EE] rounded-2xl p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <Volume2 className="h-4 w-4 text-[#0F766E]" />
                      <h3 className="font-display font-semibold text-base">{t.tabSessionTts}</h3>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button
                        onClick={() => handleGenerateTts('briefing')}
                        disabled={ttsBusy || !detail.intelligence}
                        className="px-3.5 py-2 rounded-xl bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-50 text-white text-xs font-semibold cursor-pointer inline-flex items-center gap-1.5"
                      >
                        {ttsBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                        {t.tabBriefing}
                      </button>
                      <button
                        onClick={() => handleGenerateTts('dialogue')}
                        disabled={ttsBusy || detail.segments.length === 0}
                        className="px-3.5 py-2 rounded-xl border border-[#E2E6EE] hover:bg-[#F3F4F6] disabled:opacity-50 text-xs font-semibold cursor-pointer"
                      >
                        {t.tabDialogue}
                      </button>
                    </div>
                  </div>

                  {detail.tts_artifacts.length === 0 ? (
                    <div className="py-8 text-center text-xs text-[#6B7280]">
                      Click "{t.tabBriefing}" or "{t.tabDialogue}" to synthesize speech for this session.
                    </div>
                  ) : (
                    <div className="space-y-3" dir="ltr">
                      {detail.tts_artifacts.map((art) => (
                        <div key={art.id} className="p-3 rounded-xl border border-[#E2E6EE] bg-[#F7F8FA] space-y-2">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-[#0F766E] uppercase">{art.mode}</span>
                            <span className="font-mono-tech text-[#4B5563]">
                              {art.engine} · {art.voice} · {art.duration_sec.toFixed(1)}s
                            </span>
                          </div>
                          <audio controls src={art.audio_url} className="w-full h-9" />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </section>
      </div>

      <AddAudioModal
        open={addOpen}
        onClose={() => setAddOpen(false)}
        samples={librarySamples}
        onCreated={async (m) => {
          await onRefreshMeetings();
          onSelectId(m.id);
        }}
        onOpenLibrary={onGoToLibrary}
        lang={lang}
      />
    </div>
  );
};
