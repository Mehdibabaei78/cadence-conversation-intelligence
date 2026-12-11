import type {
  AmiSampleDTO,
  AudioSourceInfo,
  BenchmarkResultDTO,
  LibrarySampleDTO,
  MeetingDetailDTO,
  MeetingSummaryDTO,
  RuntimePreferences,
  SystemHealth,
  TtsArtifactDTO,
  VoiceInfo,
} from '../types';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try {
      const j = JSON.parse(text);
      msg = j.detail || text;
    } catch {
      // ignore
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  // System
  getHealth: () => request<SystemHealth>('/api/v1/system/health'),
  getSettings: () => request<RuntimePreferences>('/api/v1/system/settings'),
  updateSettings: (prefs: RuntimePreferences) =>
    request<RuntimePreferences>('/api/v1/system/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(prefs),
    }),
  preloadModels: () =>
    request<{ ready: boolean; assets: Record<string, boolean> }>('/api/v1/system/models/preload', {
      method: 'POST',
    }),
  listLlmModels: () =>
    request<{ ok: boolean; models: string[]; error?: string }>('/api/v1/system/llm/models'),
  testLlmConnection: () =>
    request<{ ok: boolean; model?: string; reply?: string; latency_ms?: number; error?: string }>(
      '/api/v1/system/llm/test',
      { method: 'POST' }
    ),

  // Meetings
  listMeetings: () => request<MeetingSummaryDTO[]>('/api/v1/meetings'),
  getMeeting: (id: string) => request<MeetingDetailDTO>(`/api/v1/meetings/${id}`),
  deleteMeeting: (id: string) =>
    request<{ deleted: boolean }>(`/api/v1/meetings/${id}`, { method: 'DELETE' }),
  uploadMeeting: (file: File, title: string, autoRun = true, language = 'auto') => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('title', title);
    fd.append('language', language);
    fd.append('auto_run', String(autoRun));
    return request<MeetingDetailDTO>('/api/v1/meetings/upload', {
      method: 'POST',
      body: fd,
    });
  },
  runPipeline: (
    id: string,
    opts: {
      whisper_model?: string;
      diarizer?: string;
      llm_provider?: string;
      num_speakers?: number | null;
      generate_tts_briefing?: boolean;
    } = {}
  ) =>
    request<MeetingDetailDTO>(`/api/v1/meetings/${id}/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  renameSpeaker: (id: string, speaker_id: string, new_name: string) =>
    request<MeetingDetailDTO>(`/api/v1/meetings/${id}/speakers`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speaker_id, new_name }),
    }),

  // Unified Multi-Source Audio Library
  getLibrarySources: () => request<AudioSourceInfo[]>('/api/v1/library/sources'),
  getLibrarySamples: () => request<LibrarySampleDTO[]>('/api/v1/library/samples'),
  fetchLibrarySource: (opts: { source_id: string; count?: number; clip_seconds?: number }) =>
    request<LibrarySampleDTO[]>('/api/v1/library/fetch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  generateLibraryDemo: (preset: 'fa_product_meeting' | 'fa_support_call' | 'en_sprint_planning') =>
    request<LibrarySampleDTO>('/api/v1/library/generate-demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset }),
    }),
  importLibrarySample: (sampleId: string, runPipeline = true) =>
    request<MeetingDetailDTO>(`/api/v1/library/import/${encodeURIComponent(sampleId)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_pipeline: runPipeline }),
    }),
  importAudioUrl: (opts: { url: string; title?: string; language?: string; auto_run?: boolean }) =>
    request<MeetingDetailDTO>('/api/v1/library/import-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  benchmarkLibrarySample: (sampleId: string, whisperModel = 'base', diarizer = 'sherpa') =>
    request<BenchmarkResultDTO>(
      `/api/v1/library/benchmark/${encodeURIComponent(sampleId)}?whisper_model=${encodeURIComponent(whisperModel)}&diarizer=${encodeURIComponent(diarizer)}`,
      { method: 'POST' }
    ),

  // AMI Corpus & Benchmarks
  getAmiCatalog: () => request<AmiSampleDTO[]>('/api/v1/ami/catalog'),
  fetchAmi: (opts: { count?: number; subset?: 'ihm' | 'sdm'; split?: 'test' | 'validation'; clip_seconds?: number }) =>
    request<AmiSampleDTO[]>('/api/v1/ami/fetch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  importAmi: (amiId: string, runPipeline = true) =>
    request<MeetingDetailDTO>(`/api/v1/ami/import/${amiId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_pipeline: runPipeline }),
    }),
  runAmiBenchmark: (opts: { ami_meeting_id: string; whisper_model?: string; diarizer?: string }) =>
    request<BenchmarkResultDTO>('/api/v1/ami/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  listBenchmarks: () => request<BenchmarkResultDTO[]>('/api/v1/ami/benchmarks'),

  // TTS Studio
  listVoices: () => request<VoiceInfo[]>('/api/v1/tts/voices'),
  listTtsArtifacts: () => request<TtsArtifactDTO[]>('/api/v1/tts/artifacts'),
  deleteTtsArtifact: (id: string) =>
    request<{ deleted: boolean }>(`/api/v1/tts/artifacts/${id}`, { method: 'DELETE' }),
  createBriefingTts: (meetingId: string, opts: { engine?: string; voice?: string; speed?: number; custom_script?: string }) =>
    request<TtsArtifactDTO>(`/api/v1/tts/briefing/${meetingId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  createDialogueTts: (
    meetingId: string,
    opts: { engine?: string; speaker_voice_map?: Record<string, string>; max_turns?: number; speed?: number }
  ) =>
    request<TtsArtifactDTO>(`/api/v1/tts/dialogue/${meetingId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
  synthesizeCustomTts: (opts: { text: string; engine?: string; voice?: string; speed?: number; meeting_id?: string | null }) =>
    request<TtsArtifactDTO>('/api/v1/tts/synthesize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),
};

export function formatTimecode(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}
