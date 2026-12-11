import React from 'react';
import {
  Activity,
  AudioWaveform,
  FileAudio,
  Languages,
  Library,
  Radio,
  Settings,
  Volume2,
} from 'lucide-react';
import type { SystemHealth } from '../../types';
import { translations, type Lang } from '../../i18n/translations';

export type NavTab = 'workspace' | 'library' | 'realtime' | 'tts';

interface AppShellProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  onOpenSettings: () => void;
  lang: Lang;
  onToggleLang: () => void;
  health: SystemHealth | null;
  sampleCount: number;
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({
  activeTab,
  onSelectTab,
  onOpenSettings,
  lang,
  onToggleLang,
  health,
  sampleCount,
  children,
}) => {
  const t = translations[lang];

  const navItems: { id: NavTab; label: string; icon: React.ReactNode; badge?: string }[] = [
    {
      id: 'workspace',
      label: t.navWorkspace,
      icon: <FileAudio className="h-4 w-4" />,
      badge: health ? String(health.counts.meetings) : undefined,
    },
    {
      id: 'library',
      label: t.navLibrary,
      icon: <Library className="h-4 w-4" />,
      badge: sampleCount > 0 ? String(sampleCount) : undefined,
    },
    {
      id: 'realtime',
      label: t.navRealtime,
      icon: <Radio className="h-4 w-4" />,
    },
    {
      id: 'tts',
      label: t.navTts,
      icon: <Volume2 className="h-4 w-4" />,
      badge: health && health.counts.tts_artifacts > 0 ? String(health.counts.tts_artifacts) : undefined,
    },
  ];

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[#F7F8FA] text-[#111827]">
      {/* Studio Navigation Rail */}
      <aside className="w-full md:w-64 shrink-0 bg-white border-b md:border-b-0 md:border-e border-[#E2E6EE] flex flex-col justify-between">
        <div>
          <div className="px-5 py-5 border-b border-[#E2E6EE] flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-[#1D4ED8] text-white flex items-center justify-center shadow-xs">
              <AudioWaveform className="h-5 w-5" />
            </div>
            <div>
              <div className="font-display font-bold text-lg leading-tight tracking-tight">
                {t.appName}
              </div>
              <div className="text-[11px] text-[#4B5563] font-medium">{t.appSubtitle}</div>
            </div>
          </div>

          <nav className="p-3 space-y-1">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => onSelectTab(item.id)}
                  className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors cursor-pointer ${
                    active
                      ? 'bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]'
                      : 'text-[#4B5563] hover:bg-[#F3F4F6] hover:text-[#111827] border border-transparent'
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    {item.icon}
                    <span>{item.label}</span>
                  </span>
                  {item.badge !== undefined && (
                    <span
                      className={`font-mono-tech text-[11px] px-1.5 py-0.5 rounded-md ${
                        active ? 'bg-[#DBEAFE] text-[#1E40AF]' : 'bg-[#F3F4F6] text-[#4B5563]'
                      }`}
                    >
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Bottom Telemetry & Controls */}
        <div className="p-3 border-t border-[#E2E6EE] space-y-2">
          {health && (
            <button
              onClick={onOpenSettings}
              className="w-full text-start rounded-xl bg-[#F7F8FA] hover:bg-[#EEF2F6] border border-[#E2E6EE] px-3 py-2.5 text-xs space-y-1 transition-colors cursor-pointer"
            >
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 font-semibold text-[#111827]">
                  <Activity className="h-3.5 w-3.5 text-[#0F766E]" />
                  {health.cuda_available ? 'CUDA Active' : 'CPU Mode'}
                </span>
                <span className="font-mono-tech text-[11px] text-[#4B5563]">
                  {health.disk_free_gb} GB
                </span>
              </div>
              {health.gpu_name && (
                <div className="text-[11px] text-[#4B5563] truncate" title={health.gpu_name}>
                  {health.gpu_name}
                </div>
              )}
            </button>
          )}

          <div className="flex items-center gap-2">
            <button
              onClick={onToggleLang}
              className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl border border-[#E2E6EE] bg-white hover:bg-[#F3F4F6] text-xs font-medium text-[#111827] cursor-pointer"
              title="Switch English / فارسی"
            >
              <Languages className="h-3.5 w-3.5 text-[#1D4ED8]" />
              <span>{lang === 'en' ? 'فارسی' : 'English'}</span>
            </button>
            <button
              onClick={onOpenSettings}
              className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl border border-[#E2E6EE] bg-white hover:bg-[#F3F4F6] text-xs font-medium text-[#111827] cursor-pointer"
              title={t.navSettings}
            >
              <Settings className="h-3.5 w-3.5 text-[#4B5563]" />
            </button>
          </div>
        </div>
      </aside>

      <main className="flex-1 min-w-0 overflow-y-auto">{children}</main>
    </div>
  );
};
