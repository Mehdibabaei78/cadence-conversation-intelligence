import React, { useState } from 'react';
import {
  CheckCircle2,
  Clock,
  HelpCircle,
  ListTodo,
  Sparkles,
  Tag,
  Users,
} from 'lucide-react';
import { formatTimecode } from '../../lib/api';
import { getSpeakerColor, type MeetingIntelligence, type SpeakerStat } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

interface IntelligencePanelProps {
  intelligence: MeetingIntelligence | null;
  intelligenceMeta: Record<string, string> | null;
  speakerStats: SpeakerStat[];
  onSeek: (t: number) => void;
  lang: Lang;
}

export const IntelligencePanel: React.FC<IntelligencePanelProps> = ({
  intelligence,
  intelligenceMeta,
  speakerStats,
  onSeek,
  lang,
}) => {
  const t = translations[lang];
  const [prioFilter, setPrioFilter] = useState<'all' | 'high' | 'medium' | 'low'>('all');

  if (!intelligence) {
    return (
      <div className="bg-white border border-[#E2E6EE] rounded-xl p-8 text-center text-sm text-[#4B5563]">
        Run the pipeline to generate Stage 3 Structured Intelligence (Summary, Topics, Decisions, Action Items).
      </div>
    );
  }

  const actions = intelligence.action_items.filter(
    (a) => prioFilter === 'all' || a.priority === prioFilter
  );
  const speakerOrder = speakerStats.map((s) => s.speaker_id);

  return (
    <div className="space-y-4">
      {/* Executive Summary */}
      <div className="bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#1D4ED8]" />
            <h3 className="font-display font-semibold text-base">{t.executiveSummary}</h3>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium">
            <span className="px-2 py-0.5 rounded-full bg-[#EFF6FF] text-[#1D4ED8]">
              {intelligence.meeting_type.replace('_', ' ')}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-[#ECFDF5] text-[#065F46]">
              sentiment: {intelligence.sentiment_overall}
            </span>
            {intelligenceMeta && (
              <span className="font-mono-tech px-2 py-0.5 rounded-full bg-[#F3F4F6] text-[#4B5563]">
                {intelligenceMeta.provider}
              </span>
            )}
          </div>
        </div>
        <p className="text-sm leading-relaxed text-[#1F2937]" dir="ltr">
          {intelligence.executive_summary}
        </p>

        {intelligence.keywords.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 pt-1" dir="ltr">
            <Tag className="h-3.5 w-3.5 text-[#6B7280]" />
            {intelligence.keywords.map((kw) => (
              <span
                key={kw}
                className="text-[11px] px-2 py-0.5 rounded-md bg-[#F7F8FA] border border-[#E2E6EE] text-[#374151]"
              >
                {kw}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Action Items */}
      <div className="bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ListTodo className="h-4 w-4 text-[#B45309]" />
            <h3 className="font-display font-semibold text-base">
              {t.actionItems} ({actions.length})
            </h3>
          </div>
          <div className="flex items-center gap-1">
            {(['all', 'high', 'medium', 'low'] as const).map((p) => (
              <button
                key={p}
                onClick={() => setPrioFilter(p)}
                className={`px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer ${
                  prioFilter === p
                    ? 'bg-[#111827] text-white'
                    : 'bg-[#F3F4F6] text-[#4B5563] hover:bg-[#E5E7EB]'
                }`}
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2" dir="ltr">
          {actions.length === 0 && (
            <div className="text-xs text-[#6B7280]">No action items matching filter.</div>
          )}
          {actions.map((item, i) => (
            <div
              key={i}
              className="rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]/70 p-3 flex flex-col sm:flex-row sm:items-start justify-between gap-2"
            >
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`text-[10px] font-semibold uppercase px-1.5 py-0.5 rounded ${
                      item.priority === 'high'
                        ? 'bg-[#FEF2F2] text-[#B91C1C]'
                        : item.priority === 'medium'
                        ? 'bg-[#FFFBEB] text-[#B45309]'
                        : 'bg-[#F3F4F6] text-[#4B5563]'
                    }`}
                  >
                    {item.priority}
                  </span>
                  <span className="text-xs font-semibold text-[#111827]">{item.assignee}</span>
                  <span className="text-[11px] text-[#6B7280]">· {item.due_hint}</span>
                </div>
                <p className="text-sm text-[#1F2937]">{item.task}</p>
              </div>
              <button
                onClick={() => onSeek(item.timestamp)}
                className="shrink-0 inline-flex items-center gap-1 font-mono-tech text-[11px] px-2 py-1 rounded border border-[#E2E6EE] bg-white hover:bg-[#EFF6FF] hover:text-[#1D4ED8] cursor-pointer"
              >
                <Clock className="h-3 w-3" />
                {formatTimecode(item.timestamp)}
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Topic Chapters + Decisions + Open Questions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-3">
          <h3 className="font-display font-semibold text-base">{t.topicChapters}</h3>
          <div className="space-y-2.5" dir="ltr">
            {intelligence.topics.map((ch, idx) => (
              <div
                key={idx}
                onClick={() => onSeek(ch.start_time)}
                className="p-3 rounded-lg border border-[#E2E6EE] hover:border-[#93C5FD] bg-[#F7F8FA]/60 cursor-pointer space-y-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#111827]">{ch.title}</span>
                  <span className="font-mono-tech text-[11px] text-[#1D4ED8]">
                    {formatTimecode(ch.start_time)} – {formatTimecode(ch.end_time)}
                  </span>
                </div>
                <p className="text-xs text-[#4B5563]">{ch.summary}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-4">
          <div className="bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-2.5">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-[#0F766E]" />
              <h3 className="font-display font-semibold text-base">{t.decisions}</h3>
            </div>
            <div className="space-y-2" dir="ltr">
              {intelligence.decisions.length === 0 && (
                <div className="text-xs text-[#6B7280]">No explicit decisions flagged.</div>
              )}
              {intelligence.decisions.map((d, idx) => (
                <div
                  key={idx}
                  onClick={() => onSeek(d.timestamp)}
                  className="p-2.5 rounded-lg bg-[#ECFDF5]/60 border border-[#A7F3D0] cursor-pointer space-y-0.5"
                >
                  <div className="flex items-center justify-between text-[11px] text-[#065F46] font-medium">
                    <span>{d.owner}</span>
                    <span className="font-mono-tech">{formatTimecode(d.timestamp)}</span>
                  </div>
                  <p className="text-xs text-[#111827]">{d.decision}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-2.5">
            <div className="flex items-center gap-2">
              <HelpCircle className="h-4 w-4 text-[#7C3AED]" />
              <h3 className="font-display font-semibold text-base">{t.openQuestions}</h3>
            </div>
            <div className="space-y-2" dir="ltr">
              {intelligence.open_questions.length === 0 && (
                <div className="text-xs text-[#6B7280]">No open questions captured.</div>
              )}
              {intelligence.open_questions.map((q, idx) => (
                <div
                  key={idx}
                  onClick={() => onSeek(q.timestamp)}
                  className="p-2.5 rounded-lg bg-[#F5F3FF]/60 border border-[#DDD6FE] cursor-pointer space-y-0.5"
                >
                  <div className="flex items-center justify-between text-[11px] text-[#5B21B6] font-medium">
                    <span>{q.raised_by}</span>
                    <span className="font-mono-tech">{formatTimecode(q.timestamp)}</span>
                  </div>
                  <p className="text-xs text-[#111827]">{q.question}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Speaker Analytics */}
      {speakerStats.length > 0 && (
        <div className="bg-white border border-[#E2E6EE] rounded-xl p-5 space-y-3">
          <div className="flex items-center gap-2">
            <Users className="h-4 w-4 text-[#1D4ED8]" />
            <h3 className="font-display font-semibold text-base">{t.analytics}</h3>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3" dir="ltr">
            {speakerStats.map((st) => {
              const color = getSpeakerColor(st.speaker_id, speakerOrder);
              const prof = intelligence.speaker_profiles.find(
                (p) => p.speaker_id === st.speaker_name || p.speaker_id === st.speaker_id
              );
              return (
                <div
                  key={st.speaker_id}
                  className="p-3 rounded-lg border border-[#E2E6EE] bg-[#F7F8FA]/60 space-y-2"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
                      <span className="text-sm font-semibold text-[#111827]">{st.speaker_name}</span>
                    </div>
                    <span className="font-mono-tech text-xs font-semibold text-[#111827]">
                      {st.talk_ratio_pct}% ({st.talk_time_sec}s)
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-[#E5E7EB] overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{ width: `${st.talk_ratio_pct}%`, backgroundColor: color }}
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between text-[11px] text-[#4B5563]">
                    <span>{prof?.inferred_role || 'Participant'}</span>
                    <span className="font-mono-tech">
                      {st.turn_count} turns · {st.word_count} words · {st.wpm} wpm
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
