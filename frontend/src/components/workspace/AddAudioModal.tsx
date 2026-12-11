import React, { useRef, useState } from 'react';
import { Globe, Library, Loader2, Upload, X } from 'lucide-react';
import { api } from '../../lib/api';
import type { LibrarySampleDTO, MeetingDetailDTO } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface AddAudioModalProps {
  open: boolean;
  onClose: () => void;
  samples: LibrarySampleDTO[];
  onCreated: (meeting: MeetingDetailDTO) => void;
  onOpenLibrary: () => void;
  lang: Lang;
}

export const AddAudioModal: React.FC<AddAudioModalProps> = ({
  open,
  onClose,
  samples,
  onCreated,
  onOpenLibrary,
  lang,
}) => {
  const t = translations[lang];
  const [tab, setTab] = useState<'upload' | 'samples' | 'url'>('upload');
  const [title, setTitle] = useState('');
  const [language, setLanguage] = useState<'auto' | 'fa' | 'en'>('auto');
  const [url, setUrl] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  if (!open) return null;

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const m = await api.uploadMeeting(file, title.trim() || file.name.replace(/\.[^.]+$/, ''), true, language);
      onCreated(m);
      onClose();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleImportSample = async (sampleId: string) => {
    setBusy(true);
    setError(null);
    try {
      const m = await api.importLibrarySample(sampleId, true);
      onCreated(m);
      onClose();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleImportUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!url.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const m = await api.importAudioUrl({
        url: url.trim(),
        title: title.trim(),
        language,
        auto_run: true,
      });
      onCreated(m);
      onClose();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/45 backdrop-blur-[1px] flex items-center justify-center p-4">
      <div className="bg-white border border-[#E2E6EE] rounded-2xl max-w-xl w-full p-6 space-y-4 shadow-xl max-h-[90vh] overflow-y-auto">
        <div className="flex items-center justify-between">
          <h2 className="font-display font-bold text-lg text-[#111827]">{t.addAudioTitle}</h2>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-[#F3F4F6] cursor-pointer">
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Tabs */}
        <div className="grid grid-cols-3 gap-1 p-1 rounded-xl bg-[#F7F8FA] border border-[#E2E6EE]">
          {[
            { id: 'upload', label: t.tabUpload, icon: <Upload className="h-3.5 w-3.5" /> },
            { id: 'samples', label: t.tabReadySamples, icon: <Library className="h-3.5 w-3.5" /> },
            { id: 'url', label: t.tabUrl, icon: <Globe className="h-3.5 w-3.5" /> },
          ].map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id as 'upload' | 'samples' | 'url')}
              className={`flex items-center justify-center gap-1.5 py-2 px-2 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                tab === item.id ? 'bg-white text-[#1D4ED8] shadow-2xs' : 'text-[#4B5563]'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </div>

        {error && (
          <div className="p-2.5 rounded-lg bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#B91C1C]">
            {error}
          </div>
        )}

        {tab === 'upload' && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-xs font-semibold text-[#111827]">{t.titleOptional}</label>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
                />
              </div>
              <div>
                <label className="text-xs font-semibold text-[#111827]">{t.languageLabel}</label>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as 'auto' | 'fa' | 'en')}
                  className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
                >
                  <option value="auto">{t.langAuto}</option>
                  <option value="fa">{t.langFa}</option>
                  <option value="en">{t.langEn}</option>
                </select>
              </div>
            </div>

            <input
              ref={fileRef}
              type="file"
              accept="audio/*,video/*"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              onClick={() => fileRef.current?.click()}
              disabled={busy}
              className="w-full py-10 px-4 rounded-xl border-2 border-dashed border-[#CBD5E1] hover:border-[#1D4ED8] hover:bg-[#EFF6FF]/40 flex flex-col items-center justify-center gap-2 transition-colors cursor-pointer"
            >
              {busy ? (
                <Loader2 className="h-8 w-8 text-[#1D4ED8] animate-spin" />
              ) : (
                <Upload className="h-8 w-8 text-[#1D4ED8]" />
              )}
              <span className="text-xs font-semibold text-[#111827]">{t.dropAudioHint}</span>
            </button>
          </div>
        )}

        {tab === 'samples' && (
          <div className="space-y-3">
            <div className="max-h-72 overflow-y-auto space-y-2">
              {samples.map((s) => (
                <div
                  key={s.sample_id}
                  className="p-3 rounded-xl border border-[#E2E6EE] bg-[#F7F8FA]/70 flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-bold text-[#111827] truncate">{s.title}</span>
                      <span className="text-[10px] font-mono-tech px-1.5 py-0.5 rounded bg-[#EFF6FF] text-[#1D4ED8] uppercase">
                        {s.language} · {s.duration_sec.toFixed(0)}s
                      </span>
                    </div>
                    <p className="text-[11px] text-[#4B5563] truncate mt-0.5">{s.preview_text}</p>
                  </div>
                  <button
                    onClick={() => handleImportSample(s.sample_id)}
                    disabled={busy}
                    className="shrink-0 px-3 py-1.5 rounded-lg bg-[#1D4ED8] hover:bg-[#1E40AF] text-white text-xs font-semibold cursor-pointer"
                  >
                    {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : t.importAndAnalyze}
                  </button>
                </div>
              ))}
            </div>
            <button
              onClick={() => {
                onClose();
                onOpenLibrary();
              }}
              className="w-full py-2 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] rounded-lg border border-[#BFDBFE] cursor-pointer"
            >
              {t.navLibrary} →
            </button>
          </div>
        )}

        {tab === 'url' && (
          <form onSubmit={handleImportUrl} className="space-y-3">
            <div>
              <label className="text-xs font-semibold text-[#111827]">Audio URL (MP3 / WAV / OGG)</label>
              <input
                type="url"
                required
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                placeholder={t.urlPlaceholder}
                dir="ltr"
                className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
              />
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-xs font-semibold text-[#111827]">{t.titleOptional}</label>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
                />
              </div>
              <div>
                <label className="text-xs font-semibold text-[#111827]">{t.languageLabel}</label>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as 'auto' | 'fa' | 'en')}
                  className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
                >
                  <option value="auto">{t.langAuto}</option>
                  <option value="fa">{t.langFa}</option>
                  <option value="en">{t.langEn}</option>
                </select>
              </div>
            </div>
            <button
              type="submit"
              disabled={busy}
              className="w-full py-2.5 rounded-lg bg-[#1D4ED8] hover:bg-[#1E40AF] text-white text-xs font-semibold flex items-center justify-center gap-2 cursor-pointer"
            >
              {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {t.importAndAnalyze}
            </button>
          </form>
        )}
      </div>
    </div>
  );
};
