export interface WordTiming {
  word: string;
  start: number;
  end: number;
  probability: number;
}

export interface SegmentDTO {
  id: string;
  segment_index: number;
  start_time: number;
  end_time: number;
  speaker_id: string;
  speaker_name: string;
  text: string;
  confidence: number;
  words: WordTiming[];
}

export interface SpeakerStat {
  speaker_id: string;
  speaker_name: string;
  talk_time_sec: number;
  talk_ratio_pct: number;
  turn_count: number;
  word_count: number;
  avg_turn_sec: number;
  wpm: number;
  overlap_count: number;
}

export interface TopicChapter {
  title: string;
  start_time: number;
  end_time: number;
  summary: string;
  key_points: string[];
}

export interface DecisionItem {
  decision: string;
  owner: string;
  timestamp: number;
  confidence: number;
}

export interface ActionItem {
  task: string;
  assignee: string;
  priority: 'high' | 'medium' | 'low';
  due_hint: string;
  timestamp: number;
  evidence_quote: string;
}

export interface OpenQuestion {
  question: string;
  raised_by: string;
  timestamp: number;
  status: 'open' | 'resolved_later';
}

export interface SpeakerInsight {
  speaker_id: string;
  inferred_role: string;
  talk_ratio_pct: number;
  communication_style: string;
  key_contributions: string[];
}

export interface MeetingIntelligence {
  executive_summary: string;
  meeting_type: string;
  sentiment_overall: string;
  keywords: string[];
  topics: TopicChapter[];
  decisions: DecisionItem[];
  action_items: ActionItem[];
  open_questions: OpenQuestion[];
  key_entities: string[];
  speaker_profiles: SpeakerInsight[];
  briefing_script: string;
}

export interface TtsArtifactRef {
  id: string;
  mode: string;
  engine: string;
  voice: string;
  audio_url: string;
  duration_sec: number;
  created_at: string;
}

export interface MeetingSummaryDTO {
  id: string;
  title: string;
  source: 'upload' | 'ami' | 'realtime';
  ami_meeting_id: string | null;
  audio_url: string;
  duration_sec: number;
  language: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  current_stage: string;
  progress_pct: number;
  speaker_count: number;
  segment_count: number;
  has_intelligence: boolean;
  created_at: string;
  updated_at: string;
}

export interface MeetingDetailDTO {
  id: string;
  title: string;
  source: 'upload' | 'ami' | 'realtime';
  ami_meeting_id: string | null;
  audio_url: string;
  duration_sec: number;
  sample_rate: number;
  language: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  current_stage: string;
  progress_pct: number;
  stage_timings: Record<string, number>;
  waveform_peaks: number[];
  speaker_stats: SpeakerStat[];
  segments: SegmentDTO[];
  intelligence: MeetingIntelligence | null;
  intelligence_meta: Record<string, string> | null;
  tts_artifacts: TtsArtifactRef[];
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface AudioSourceInfo {
  id: string;
  name_en: string;
  name_fa: string;
  description_en: string;
  description_fa: string;
  language: string;
  category: string;
  supports_benchmark: boolean;
}

export interface LibrarySampleDTO {
  sample_id: string;
  source_id: string;
  title: string;
  language: string;
  duration_sec: number;
  speaker_count: number;
  speakers: string[];
  turn_count: number;
  audio_url: string;
  has_ground_truth: boolean;
  preview_text: string;
}

export interface AmiSampleDTO {
  ami_meeting_id: string;
  subset: 'ihm' | 'sdm';
  split: string;
  duration_sec: number;
  speaker_count: number;
  speakers: string[];
  utterance_count: number;
  audio_url: string;
  cached: boolean;
  has_reference_transcript: boolean;
  preview_text: string;
}

export interface BenchmarkResultDTO {
  id: string;
  ami_meeting_id: string;
  subset: string;
  asr_model: string;
  diarizer: string;
  wer: number;
  cer: number;
  der: number;
  missed_speech_rate: number;
  false_alarm_rate: number;
  speaker_confusion_rate: number;
  rtf: number;
  audio_duration_sec: number;
  processing_sec: number;
  details: Record<string, unknown>;
  created_at: string;
}

export interface VoiceInfo {
  id: string;
  name: string;
  engine: 'kokoro' | 'edge';
  language: string;
  gender: string;
  description: string;
}

export interface TtsArtifactDTO {
  id: string;
  meeting_id: string | null;
  mode: string;
  engine: string;
  voice: string;
  text_input: string;
  audio_url: string;
  duration_sec: number;
  created_at: string;
}

export interface SystemHealth {
  status: string;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_total_mb: number;
  vram_allocated_mb: number;
  ffmpeg_available: boolean;
  loaded_whisper_models: string[];
  loaded_llm: string | null;
  assets_ready: {
    diarization: boolean;
    kokoro_tts: boolean;
  };
  disk_free_gb: number;
  counts: {
    meetings: number;
    ami_cached: number;
    tts_artifacts: number;
    benchmarks: number;
  };
}

export interface RuntimePreferences {
  whisper_model: 'tiny' | 'base' | 'small' | 'medium' | 'large-v3-turbo';
  diarizer: 'sherpa' | 'pyannote' | 'acoustic_fallback';
  llm_provider: 'auto' | 'extractive' | 'local_llm' | 'openai_compatible';
  local_llm_model: string;
  openai_api_key: string;
  openai_base_url: string;
  openai_model: string;
  hf_token: string;
  tts_engine: 'kokoro' | 'edge';
  tts_voice: string;
}

export const SPEAKER_COLORS = [
  '#1D4ED8', // Signal Cobalt
  '#0F766E', // Deep Teal
  '#B45309', // Studio Ochre
  '#7C3AED', // Indigo Violet
  '#BE123C', // Rosewood
  '#0369A1', // Cerulean
];

export function getSpeakerColor(speakerId: string, allIds?: string[]): string {
  if (allIds && allIds.length > 0) {
    const idx = allIds.indexOf(speakerId);
    if (idx >= 0) return SPEAKER_COLORS[idx % SPEAKER_COLORS.length];
  }
  const m = speakerId.match(/(\d+)$/);
  const num = m ? parseInt(m[1], 10) : speakerId.charCodeAt(0);
  return SPEAKER_COLORS[num % SPEAKER_COLORS.length];
}
