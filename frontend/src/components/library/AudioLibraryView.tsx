import React, { useEffect, useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  DownloadCloud,
  Globe,
  Loader2,
  Play,
  Sparkles,
} from 'lucide-react';
import { api } from '../../lib/api';
import type { AudioSourceInfo, BenchmarkResultDTO, LibrarySampleDTO } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface AudioLibraryViewProps {
  sources: AudioSourceInfo[];
  samples: LibrarySampleDTO[];
  onRefreshSamples: () => Promise<void>;
  onImportedMeeting: (meetingId: string) => void;
  lang: Lang;
}

export const AudioLibraryView: React.FC<AudioLibraryViewProps> = ({
  sources,
  samples,
  onRefreshSamples,
  onImportedMeeting,
  lang,
}) => {
  const t = translations[lang];
  const [benchmarks, setBenchmarks] = useState<BenchmarkResultDTO[]>([]);
  const [langFilter, setLangFilter] = useState<'all' | 'fa' | 'en'>('all');
  const [fetchingSrc, setFetchingSrc] = useState<string | null>(null);
  const [demoBusy, setDemoBusy] = useState<string | null>(null);
  const [runningId, setRunningId] = useState<string | null>(null);
  const [importingId, setImportingId] = useState<string | null>(null);
  const [whisperModel, setWhisperModel] = useState('base');
  const [error, setError] = useState<string | null>(null);

  const loadBenchmarks = async () => {
    try {
      setBenchmarks(await api.listBenchmarks());
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadBenchmarks();
  }, []);

  const handleFetchSource = async (sourceId: string) => {
    setFetchingSrc(sourceId);
    setError(null);
    try {
      await api.fetchLibrarySource({ source_id: sourceId, count: 1, clip_seconds: 45 });
      await onRefreshSamples();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setFetchingSrc(null);
    }
  };

  const handleGenerateDemo = async (preset: 'fa_product_meeting' | 'fa_support_call' | 'en_sprint_planning') => {
    setDemoBusy(preset);
    setError(null);
    try {
      await api.generateLibraryDemo(preset);
      await onRefreshSamples();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setDemoBusy(null);
    }
  };

  const handleImport = async (sampleId: string) => {
    setImportingId(sampleId);
    setError(null);
    try {
      const m = await api.importLibrarySample(sampleId, true);
      onImportedMeeting(m.id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setImportingId(null);
    }
  };

  const handleBenchmark = async (sampleId: string) => {
    setRunningId(sampleId);
    setError(null);
    try {
      await api.benchmarkLibrarySample(sampleId, whisperModel, 'sherpa');
      await loadBenchmarks();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setRunningId(null);
    }
  };

  const filteredSamples = samples.filter((s) => langFilter === 'all' || s.language === langFilter);

  const avgWer =
    benchmarks.length > 0 ? (benchmarks.reduce((a, b) => a + b.wer, 0) / benchmarks.length) * 100 : null;
  const avgDer =
    benchmarks.length > 0 ? (benchmarks.reduce((a, b) => a + b.der, 0) / benchmarks.length) * 100 : null;
  const avgRtf =
    benchmarks.length > 0 ? benchmarks.reduce((a, b) => a + b.rtf, 0) / benchmarks.length : null;

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-[#111827]">{t.libraryTitle}</h1>
        <p className="text-sm text-[#4B5563] mt-0.5">{t.libraryDesc}</p>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#B91C1C]">
          {error}
        </div>
      )}

      {/* Instant Multi-Speaker Demos */}
      <div className="bg-white border border-[#E2E6EE] rounded-2xl p-5 space-y-3">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-[#1D4ED8]" />
          <h2 className="font-display font-semibold text-base">{t.instantDemosTitle}</h2>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {[
            { id: 'fa_product_meeting' as const, label: t.demoFaProduct, badge: 'FA · 2 Speakers' },
            { id: 'fa_support_call' as const, label: t.demoFaSupport, badge: 'FA · 2 Speakers' },
            { id: 'en_sprint_planning' as const, label: t.demoEnSprint, badge: 'EN · 2 Speakers' },
          ].map((d) => (
            <button
              key={d.id}
              onClick={() => handleGenerateDemo(d.id)}
              disabled={demoBusy === d.id}
              className="p-3.5 rounded-xl border border-[#E2E6EE] bg-[#F7F8FA] hover:border-[#1D4ED8] hover:bg-[#EFF6FF]/60 text-start transition-colors flex items-center justify-between gap-2 cursor-pointer"
            >
              <div>
                <div className="text-xs font-bold text-[#111827]">{d.label}</div>
                <div className="font-mono-tech text-[11px] text-[#4B5563] mt-0.5">{d.badge}</div>
              </div>
              {demoBusy === d.id ? (
                <Loader2 className="h-4 w-4 animate-spin text-[#1D4ED8] shrink-0" />
              ) : (
                <Sparkles className="h-4 w-4 text-[#1D4ED8] shrink-0" />
              )}
            </button>
          ))}
        </div>
      </div>

      {/* 6 Online HuggingFace Sources */}
      <div className="space-y-3">
        <div className="flex items-center gap-2">
          <Globe className="h-4 w-4 text-[#0F766E]" />
          <h2 className="font-display font-semibold text-base">{t.sourcesTitle}</h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {sources.map((src) => (
            <div
              key={src.id}
              className="bg-white border border-[#E2E6EE] rounded-2xl p-4 flex flex-col justify-between gap-3"
            >
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-display font-bold text-sm text-[#111827]">
                    {lang === 'fa' ? src.name_fa : src.name_en}
                  </span>
                  <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[#EFF6FF] text-[#1D4ED8] uppercase">
                    {src.language}
                  </span>
                </div>
                <p className="text-xs text-[#4B5563] leading-relaxed">
                  {lang === 'fa' ? src.description_fa : src.description_en}
                </p>
              </div>

              <button
                onClick={() => handleFetchSource(src.id)}
                disabled={fetchingSrc === src.id}
                className="w-full py-2 px-3 rounded-xl border border-[#1D4ED8] text-[#1D4ED8] hover:bg-[#EFF6FF] text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
              >
                {fetchingSrc === src.id ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <DownloadCloud className="h-3.5 w-3.5" />
                )}
                {t.fetchClip}
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Cached Ready Samples */}
      <div className="bg-white border border-[#E2E6EE] rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display font-semibold text-base">
            {t.readySamplesTitle} ({filteredSamples.length})
          </h2>

          <div className="flex flex-wrap items-center gap-2">
            {(['all', 'fa', 'en'] as const).map((lf) => (
              <button
                key={lf}
                onClick={() => setLangFilter(lf)}
                className={`px-2.5 py-1 rounded-lg text-xs font-semibold cursor-pointer ${
                  langFilter === lf ? 'bg-[#111827] text-white' : 'bg-[#F3F4F6] text-[#4B5563]'
                }`}
              >
                {lf === 'all' ? t.filterAll : lf.toUpperCase()}
              </button>
            ))}
            <select
              value={whisperModel}
              onChange={(e) => setWhisperModel(e.target.value)}
              className="px-2.5 py-1 rounded-lg border border-[#E2E6EE] bg-[#F7F8FA] text-xs"
            >
              <option value="tiny">ASR: tiny</option>
              <option value="base">ASR: base</option>
              <option value="small">ASR: small</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3" dir="ltr">
          {filteredSamples.map((s) => (
            <div key={s.sample_id} className="p-4 rounded-xl border border-[#E2E6EE] bg-[#F7F8FA]/70 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <span className="font-display font-bold text-sm text-[#111827] block truncate">{s.title}</span>
                  <span className="text-[11px] font-mono-tech text-[#4B5563]">
                    {s.source_id} · {s.language.toUpperCase()} · {s.duration_sec.toFixed(1)}s · {s.speaker_count} speakers
                  </span>
                </div>
              </div>
              <p className="text-xs text-[#4B5563] line-clamp-2">{s.preview_text}</p>
              <audio controls src={s.audio_url} className="w-full h-8" />
              <div className="flex items-center gap-2 pt-1">
                <button
                  onClick={() => handleImport(s.sample_id)}
                  disabled={importingId === s.sample_id}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl bg-[#1D4ED8] hover:bg-[#1E40AF] text-white text-xs font-semibold cursor-pointer"
                >
                  {importingId === s.sample_id ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ArrowRight className="h-3.5 w-3.5" />
                  )}
                  {t.openInWorkspace}
                </button>
                {s.has_ground_truth && (
                  <button
                    onClick={() => handleBenchmark(s.sample_id)}
                    disabled={runningId === s.sample_id}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl border border-[#1D4ED8] text-[#1D4ED8] hover:bg-[#EFF6FF] text-xs font-semibold cursor-pointer"
                  >
                    {runningId === s.sample_id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5" />
                    )}
                    {t.runBenchmark}
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Benchmark KPI & Table */}
      <div className="bg-white border border-[#E2E6EE] rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-[#1D4ED8]" />
            <h2 className="font-display font-semibold text-base">{t.benchmarkHistory}</h2>
          </div>
          <div className="flex flex-wrap gap-3 text-xs font-mono-tech" dir="ltr">
            <span>Mean WER: <strong className="text-[#1D4ED8]">{avgWer !== null ? `${avgWer.toFixed(1)}%` : '—'}</strong></span>
            <span>Mean DER: <strong className="text-[#0F766E]">{avgDer !== null ? `${avgDer.toFixed(1)}%` : '—'}</strong></span>
            <span>Mean RTF: <strong>{avgRtf !== null ? `${avgRtf.toFixed(3)}x` : '—'}</strong></span>
          </div>
        </div>

        <div className="overflow-x-auto" dir="ltr">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-[#E2E6EE] text-[#4B5563]">
                <th className="py-2 pe-3">Sample</th>
                <th className="py-2 pe-3">Source</th>
                <th className="py-2 pe-3">WER</th>
                <th className="py-2 pe-3">CER</th>
                <th className="py-2 pe-3">DER</th>
                <th className="py-2 pe-3">RTF</th>
              </tr>
            </thead>
            <tbody>
              {benchmarks.map((b) => (
                <tr key={b.id} className="border-b border-[#F3F4F6] font-mono-tech">
                  <td className="py-2.5 pe-3 font-semibold text-[#111827]">{b.ami_meeting_id}</td>
                  <td className="py-2.5 pe-3 text-[#4B5563]">{b.subset} ({b.asr_model}+{b.diarizer})</td>
                  <td className="py-2.5 pe-3 text-[#1D4ED8] font-semibold">{(b.wer * 100).toFixed(1)}%</td>
                  <td className="py-2.5 pe-3">{(b.cer * 100).toFixed(1)}%</td>
                  <td className="py-2.5 pe-3 text-[#0F766E] font-semibold">{(b.der * 100).toFixed(1)}%</td>
                  <td className="py-2.5 pe-3">{b.rtf.toFixed(3)}x</td>
                </tr>
              ))}
              {benchmarks.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-[#6B7280] font-sans">
                    No benchmark runs yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
