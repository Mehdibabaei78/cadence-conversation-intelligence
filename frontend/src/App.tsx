import React, { useEffect, useState } from 'react';
import { api } from './lib/api';
import type { AudioSourceInfo, LibrarySampleDTO, MeetingSummaryDTO, SystemHealth } from './types';
import type { Lang } from './i18n/translations';
import { AppShell, type NavTab } from './components/layout/AppShell';
import { WorkspaceView } from './components/workspace/WorkspaceView';
import { AudioLibraryView } from './components/library/AudioLibraryView';
import { RealtimeStudio } from './components/realtime/RealtimeStudio';
import { TtsStudio } from './components/tts/TtsStudio';
import { SettingsModal } from './components/settings/SettingsModal';

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('workspace');
  const [lang, setLang] = useState<Lang>('fa');
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [meetings, setMeetings] = useState<MeetingSummaryDTO[]>([]);
  const [selectedMeetingId, setSelectedMeetingId] = useState<string | null>(null);
  const [sources, setSources] = useState<AudioSourceInfo[]>([]);
  const [librarySamples, setLibrarySamples] = useState<LibrarySampleDTO[]>([]);

  useEffect(() => {
    document.documentElement.dir = lang === 'fa' ? 'rtl' : 'ltr';
    document.documentElement.lang = lang;
  }, [lang]);

  const refreshHealth = async () => {
    try {
      setHealth(await api.getHealth());
    } catch {
      // ignore initial boot timing
    }
  };

  const refreshMeetings = async () => {
    try {
      const list = await api.listMeetings();
      setMeetings(list);
      if (!selectedMeetingId && list.length > 0) {
        setSelectedMeetingId(list[0].id);
      }
    } catch {
      // ignore
    }
  };

  const refreshLibrary = async () => {
    try {
      const [src, smp] = await Promise.all([api.getLibrarySources(), api.getLibrarySamples()]);
      setSources(src);
      setLibrarySamples(smp);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshHealth();
    refreshMeetings();
    refreshLibrary();
  }, []);

  const handleOpenMeeting = async (id: string) => {
    await refreshMeetings();
    await refreshHealth();
    setSelectedMeetingId(id);
    setActiveTab('workspace');
  };

  return (
    <AppShell
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      onOpenSettings={() => setSettingsOpen(true)}
      lang={lang}
      onToggleLang={() => setLang((prev) => (prev === 'en' ? 'fa' : 'en'))}
      health={health}
      sampleCount={librarySamples.length}
    >
      {activeTab === 'workspace' && (
        <WorkspaceView
          meetings={meetings}
          selectedId={selectedMeetingId}
          onSelectId={setSelectedMeetingId}
          onRefreshMeetings={async () => {
            await refreshMeetings();
            await refreshHealth();
          }}
          librarySamples={librarySamples}
          onGoToLibrary={() => setActiveTab('library')}
          lang={lang}
        />
      )}

      {activeTab === 'library' && (
        <AudioLibraryView
          sources={sources}
          samples={librarySamples}
          onRefreshSamples={async () => {
            await refreshLibrary();
            await refreshHealth();
          }}
          onImportedMeeting={handleOpenMeeting}
          lang={lang}
        />
      )}

      {activeTab === 'realtime' && (
        <RealtimeStudio
          librarySamples={librarySamples}
          onSessionSaved={handleOpenMeeting}
          lang={lang}
        />
      )}

      {activeTab === 'tts' && (
        <TtsStudio
          meetings={meetings}
          lang={lang}
          onArtifactChange={refreshHealth}
        />
      )}

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        lang={lang}
        onSaved={refreshHealth}
      />
    </AppShell>
  );
}

export default App;
