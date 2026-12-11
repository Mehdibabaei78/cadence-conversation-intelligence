import React from 'react';
import { Check, Loader2, AlertCircle } from 'lucide-react';
import { translations, type Lang } from '../../i18n/translations';

interface PipelineStepperProps {
  status: string;
  currentStage: string;
  progressPct: number;
  stageTimings: Record<string, number>;
  hasTts: boolean;
  lang: Lang;
}

export const PipelineStepper: React.FC<PipelineStepperProps> = ({
  status,
  currentStage,
  progressPct,
  stageTimings,
  hasTts,
  lang,
}) => {
  const t = translations[lang];

  const stages = [
    {
      key: 'stage_1_transcription',
      label: t.stage1,
      done: progressPct >= 40 || status === 'completed',
      time: stageTimings.transcription_sec,
    },
    {
      key: 'stage_2_diarization',
      label: t.stage2,
      done: progressPct >= 72 || status === 'completed',
      time: stageTimings.diarization_sec,
    },
    {
      key: 'stage_3_structured_output',
      label: t.stage3,
      done: progressPct >= 90 || status === 'completed',
      time: stageTimings.structured_output_sec,
    },
    {
      key: 'stage_5_tts',
      label: t.stage5,
      done: hasTts || stageTimings.tts_sec !== undefined,
      time: stageTimings.tts_sec,
    },
  ];

  return (
    <div className="bg-white border border-[#E2E6EE] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-3 flex-1">
        {stages.map((st, idx) => {
          const active = status === 'running' && currentStage === st.key;
          const failed = status === 'failed' && currentStage === 'failed' && !st.done;
          return (
            <React.Fragment key={st.key}>
              <div className="flex items-center gap-2">
                <div
                  className={`h-6 w-6 rounded-full flex items-center justify-center text-xs font-semibold ${
                    st.done
                      ? 'bg-[#0F766E] text-white'
                      : active
                      ? 'bg-[#1D4ED8] text-white'
                      : failed
                      ? 'bg-[#DC2626] text-white'
                      : 'bg-[#F3F4F6] text-[#6B7280]'
                  }`}
                >
                  {st.done ? (
                    <Check className="h-3.5 w-3.5" />
                  ) : active ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : failed ? (
                    <AlertCircle className="h-3.5 w-3.5" />
                  ) : (
                    idx + 1
                  )}
                </div>
                <div>
                  <div className="text-xs font-semibold text-[#111827]">{st.label}</div>
                  {st.time !== undefined && (
                    <div className="font-mono-tech text-[10px] text-[#4B5563]">{st.time.toFixed(2)}s</div>
                  )}
                </div>
              </div>
              {idx < stages.length - 1 && (
                <div className="hidden sm:block h-px w-6 bg-[#E2E6EE]" />
              )}
            </React.Fragment>
          );
        })}
      </div>

      <div className="flex items-center gap-2">
        <span
          className={`text-xs font-medium px-2.5 py-1 rounded-full ${
            status === 'completed'
              ? 'bg-[#ECFDF5] text-[#065F46]'
              : status === 'running'
              ? 'bg-[#EFF6FF] text-[#1D4ED8]'
              : status === 'failed'
              ? 'bg-[#FEF2F2] text-[#991B1B]'
              : 'bg-[#F3F4F6] text-[#4B5563]'
          }`}
        >
          {status === 'running' ? `${progressPct}%` : status.toUpperCase()}
        </span>
      </div>
    </div>
  );
};
