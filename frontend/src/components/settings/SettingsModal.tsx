import React, { useEffect, useState } from 'react';
import { Download, Loader2, RefreshCw, Save, Sparkles, X } from 'lucide-react';
import { api } from '../../lib/api';
import type { RuntimePreferences } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  lang: Lang;
  onSaved: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({ open, onClose, lang, onSaved }) => {
  const t = translations[lang];
  const [prefs, setPrefs] = useState<RuntimePreferences | null>(null);
  const [saving, setSaving] = useState(false);
  const [preloading, setPreloading] = useState(false);
  const [testingLlm, setTestingLlm] = useState(false);
  const [fetchingModels, setFetchingModels] = useState(false);
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [msg, setMsg] = useState<{ text: string; isError?: boolean } | null>(null);

  useEffect(() => {
    if (open) {
      api.getSettings().then(setPrefs).catch(() => {});
      setMsg(null);
    }
  }, [open]);

  if (!open || !prefs) return null;

  const handleSave = async () => {
    setSaving(true);
    setMsg(null);
    try {
      await api.updateSettings(prefs);
      setMsg({ text: 'Settings saved.' });
      onSaved();
    } catch (err) {
      setMsg({ text: (err as Error).message, isError: true });
    } finally {
      setSaving(false);
    }
  };

  const handleFetchModels = async () => {
    setFetchingModels(true);
    setMsg(null);
    try {
      await api.updateSettings(prefs);
      const res = await api.listLlmModels();
      if (res.ok && res.models.length > 0) {
        setAvailableModels(res.models);
        setMsg({ text: `Loaded ${res.models.length} model(s) from endpoint.` });
      } else {
        setMsg({ text: res.error || 'No models returned.', isError: true });
      }
    } catch (err) {
      setMsg({ text: (err as Error).message, isError: true });
    } finally {
      setFetchingModels(false);
    }
  };

  const handleTestLlm = async () => {
    setTestingLlm(true);
    setMsg(null);
    try {
      await api.updateSettings(prefs);
      const res = await api.testLlmConnection();
      if (res.ok) {
        setMsg({ text: `Connected to ${res.model} (${res.latency_ms}ms): "${res.reply}"` });
      } else {
        setMsg({ text: `LLM connection failed: ${res.error}`, isError: true });
      }
    } catch (err) {
      setMsg({ text: (err as Error).message, isError: true });
    } finally {
      setTestingLlm(false);
    }
  };

  const handlePreload = async () => {
    setPreloading(true);
    setMsg(null);
    try {
      const res = await api.preloadModels();
      setMsg({
        text: res.ready ? 'All ONNX diarization & Kokoro TTS assets ready.' : 'Some assets incomplete.',
        isError: !res.ready,
      });
      onSaved();
    } catch (err) {
      setMsg({ text: (err as Error).message, isError: true });
    } finally {
      setPreloading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
      <div className="bg-white border border-[#E2E6EE] rounded-2xl max-w-xl w-full p-6 space-y-4 shadow-xl max-h-[90vh] overflow-y-auto">
        <div className="flex items-center justify-between">
          <h2 className="font-display font-bold text-lg">{t.settingsTitle}</h2>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-[#F3F4F6] cursor-pointer">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3" dir="ltr">
          <div>
            <label className="text-xs font-semibold text-[#111827]">Stage 1: Whisper Model</label>
            <select
              value={prefs.whisper_model}
              onChange={(e) => setPrefs({ ...prefs, whisper_model: e.target.value as RuntimePreferences['whisper_model'] })}
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            >
              <option value="tiny">tiny (fastest)</option>
              <option value="base">base (balanced)</option>
              <option value="small">small (high accuracy)</option>
              <option value="medium">medium</option>
              <option value="large-v3-turbo">large-v3-turbo</option>
            </select>
          </div>

          <div>
            <label className="text-xs font-semibold text-[#111827]">Stage 2: Diarizer</label>
            <select
              value={prefs.diarizer}
              onChange={(e) => setPrefs({ ...prefs, diarizer: e.target.value as RuntimePreferences['diarizer'] })}
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            >
              <option value="sherpa">sherpa-onnx (Pyannote 3.0 + WeSpeaker)</option>
              <option value="pyannote">pyannote.audio (requires HF Token)</option>
              <option value="acoustic_fallback">Acoustic fallback</option>
            </select>
          </div>

          <div>
            <label className="text-xs font-semibold text-[#111827]">Stage 3: Structured Output LLM</label>
            <select
              value={prefs.llm_provider}
              onChange={(e) => setPrefs({ ...prefs, llm_provider: e.target.value as RuntimePreferences['llm_provider'] })}
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            >
              <option value="auto">Auto (API Key if set, else Extractive)</option>
              <option value="extractive">Extractive NLP (Instant Offline)</option>
              <option value="local_llm">Local LLM (Qwen2.5-1.5B-Instruct)</option>
              <option value="openai_compatible">OpenAI / Gemini / Ollama API</option>
            </select>
          </div>

          <div>
            <label className="text-xs font-semibold text-[#111827]">Stage 5: Default TTS Engine</label>
            <select
              value={prefs.tts_engine}
              onChange={(e) => setPrefs({ ...prefs, tts_engine: e.target.value as RuntimePreferences['tts_engine'] })}
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            >
              <option value="kokoro">Kokoro ONNX (Local Neural)</option>
              <option value="edge">Edge Neural (EN / فارسی)</option>
            </select>
          </div>

          <div className="sm:col-span-2">
            <label className="text-xs font-semibold text-[#111827]">OpenAI-Compatible Base URL</label>
            <input
              value={prefs.openai_base_url}
              onChange={(e) => setPrefs({ ...prefs, openai_base_url: e.target.value })}
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            />
          </div>

          <div className="sm:col-span-2">
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold text-[#111827]">OpenAI-Compatible Model</label>
              <button
                type="button"
                onClick={handleFetchModels}
                disabled={fetchingModels}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[#1D4ED8] hover:underline cursor-pointer"
              >
                {fetchingModels ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />}
                Fetch Models
              </button>
            </div>
            <input
              list="cadence-llm-models"
              value={prefs.openai_model}
              onChange={(e) => setPrefs({ ...prefs, openai_model: e.target.value })}
              placeholder="e.g. qwen3.8-27b, gpt-4o-mini"
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            />
            <datalist id="cadence-llm-models">
              {availableModels.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
          </div>

          <div>
            <label className="text-xs font-semibold text-[#111827]">OpenAI-Compatible API Key</label>
            <input
              type="password"
              value={prefs.openai_api_key}
              onChange={(e) => setPrefs({ ...prefs, openai_api_key: e.target.value })}
              placeholder="Optional"
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            />
          </div>

          <div>
            <label className="text-xs font-semibold text-[#111827]">HuggingFace Token (optional)</label>
            <input
              type="password"
              value={prefs.hf_token}
              onChange={(e) => setPrefs({ ...prefs, hf_token: e.target.value })}
              placeholder="Only needed for pyannote.audio"
              className="mt-1 w-full px-3 py-2 text-xs rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]"
            />
          </div>
        </div>

        {msg && (
          <div
            className={`text-xs p-2.5 rounded-lg border ${
              msg.isError
                ? 'bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]'
                : 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]'
            }`}
          >
            {msg.text}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#E2E6EE]">
          <div className="flex items-center gap-2">
            <button
              onClick={handlePreload}
              disabled={preloading}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-[#E2E6EE] hover:bg-[#F3F4F6] text-xs font-semibold cursor-pointer"
            >
              {preloading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
              {t.preloadModels}
            </button>
            <button
              onClick={handleTestLlm}
              disabled={testingLlm}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-[#BFDBFE] bg-[#EFF6FF] hover:bg-[#DBEAFE] text-[#1D4ED8] text-xs font-semibold cursor-pointer"
            >
              {testingLlm ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              {t.testLlm}
            </button>
          </div>

          <button
            onClick={handleSave}
            disabled={saving}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#1D4ED8] hover:bg-[#1E40AF] text-white text-xs font-semibold cursor-pointer"
          >
            {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
            {t.saveSettings}
          </button>
        </div>
      </div>
    </div>
  );
};
